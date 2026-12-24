"""Single-stream GPU deployment. Graph buffers belong to one engine, one caller."""
from pathlib import Path
import sys,time,contextlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from timing_base import p,N,v,read,save,digest,torch,np,setup,config,Predictor,sync
from student import ChipNet
from torch.nn import functional as F
fd=N.fast_detector
fm=N.fast_masks
ORIGINAL=fd.boxes_for
# Detector profile, general mask, mask rotation count, candidate cutoff, graph
SPECS={
    'base':('dual2','teacher',4,0.,False),
    'graph':('dual2','teacher',4,0.,True),
    'half':('dual2','teacher',2,0.,True),
    'trim':('dual2','teacher',4,.07,True),
    'half_trim':('dual2','teacher',2,.07,True),
    'single':('dual2','teacher',1,.07,True),
    'dw':('dual2','dw',2,.07,True),
    'dense':('dual2','dense',2,.07,True),
    'partial':('dual2','partial',2,.07,True),
    'native':('native','teacher',4,0.,False),
    'quick':('native','teacher',2,.07,True)
}
class Graph:
    def __init__(self,x,op,pool):
        # Input/output storage is private to this graph. All shared pool
        # intermediates have finished before the next graph is replayed.
        self.input=torch.empty_like(x)
        self.input.copy_(x)
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):op(self.input)
        torch.cuda.current_stream().wait_stream(s)
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,pool=pool,stream=s):
            self.y=op(self.input)
    def __call__(self,x):
        assert x.shape==self.input.shape and x.dtype==self.input.dtype
        self.input.copy_(x);self.g.replay()
        return self.y

def lattice(net,x,sizes,turns):
    base=x.float()[None,None]/255.
    blocks=[]
    for side in sizes:
        image=base if side==800 else F.interpolate(base,size=(side,side),mode='bilinear',align_corners=False)
        batch=torch.cat([image.rot90(k,(-2,-1)) for k in range(turns)],dim=0)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            cls,reg,_=net(batch)
        blocks.append(fd._lattice(cls,reg))
    return torch.stack(blocks)

class GraphDetector:
    def __init__(self,pool):
        self.cache={};self.pool=pool
    def __call__(self,detectors,gray,mode='all'):
        sizes,turns=fd.PROFILES[mode] if isinstance(mode,str) else mode
        assert len(detectors)==1 and gray.dtype==np.uint8 and gray.shape==(800,800)
        net=detectors[0]
        x=torch.from_numpy(np.ascontiguousarray(gray)).to('cuda')
        key=(id(net),sizes,turns)
        if key not in self.cache:
            self.cache[key]=Graph(x,lambda t:lattice(net,t,sizes,turns),self.pool)
        raw=self.cache[key](x).cpu().numpy()
        if not np.isfinite(raw).all():raise ValueError('detector output')
        rows=fd.baseline.fuse([fd.baseline._invert(raw[i,k],k,side)
            for i,side in enumerate(sizes) for k in range(turns)])
        for r in rows:
            r[2]=min(800.,r[2]+1.)
            r[3]=min(800.,r[3]+1.)
        return fd.assemble.merge([rows],[1.],.02)

class GraphHead(torch.nn.Module):
    def __init__(self,net,pool):
        super().__init__();self.net=net;self.pool=pool;self.cache={};self.eval()
    def call(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            return self.net(x)
    def forward(self,x):
        n=len(x)
        if n not in (1,2,4,8,16,32,64):return self.call(x)
        if n not in self.cache:self.cache[n]=Graph(x,self.call,self.pool)
        return self.cache[n](x)

@contextlib.contextmanager
def scoring_only():
    ranking=v.deploy.outline.ranking
    prev=ranking.features
    try:
        # Ranking uses masks/scores directly here. The 26 diagnostics are
        # only a training export; retain their row width for upstream shape checks.
        ranking.features=lambda *args:[0.]*26
        yield
    finally:ranking.features=prev

def load_student(a,k):
    f=a.private/k/'ema.pt'
    meta=read(HERE/'results/training.json')[k]
    assert meta['sha']==digest(f) and meta['architecture']==digest(HERE/'student.py')
    net=ChipNet(k)
    net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    return net.eval().to('cuda',memory_format=torch.channels_last)

class Engine:
    def __init__(self,a,profiles):
        self.plans=setup(a)
        # The two general scale policies share exactly the same trained weights.
        self.ref=Predictor(a,config('dual2'),self.plans['dual2'])
        self.model=self.ref.net.model
        self.pool=torch.cuda.graph_pool_handle()
        self.boxes=GraphDetector(self.pool)
        self.heads={'teacher':self.model.heads[0]}
        for k in {SPECS[key][1] for key in profiles} - {'teacher'}:self.heads[k]=load_student(a,k)
        self.graphs={k:GraphHead(net,self.pool) for k,net in self.heads.items()}
    def params(self,key):
        n=lambda net:sum(x.numel() for x in net.parameters())
        return self.ref.params-n(self.heads['teacher'])+n(self.heads[SPECS[key][1]])
    def query(self,g,boxes):
        if not boxes:return np.empty(0)
        d={k:torch.from_numpy(t).to('cuda') for k,t in zip(('image','geom','neighbors','relation','valid'),
            N.query_data.features(g,np.array(boxes,'f')))}
        idx=torch.arange(len(boxes),device='cuda')
        x=torch.stack([m(d,idx).sigmoid() for m in self.model.rank]).cpu().numpy()
        assert np.isfinite(x).all()
        return np.mean(x,axis=0)
    def candidates(self,g,arm):
        boxes=self.boxes(self.model.detectors,g,arm)
        return boxes,self.query(g,boxes)
    def segment(self,g,i,boxes,q,key):
        arm,head,turns,cut,_=SPECS[key]
        if cut and len(boxes)>2:
            scores=np.asarray([b[4]**.288*max(.001,float(x))**.432 for b,x in zip(boxes,q)])
            chosen=scores>=cut
            chosen[np.argsort(-scores,kind='stable')[:2]]=True
            boxes=[b for b,keep in zip(boxes,chosen) if keep];q=q[chosen]
        if not boxes:return [],0
        fm.fields_for([self.graphs[head]],self.model.edge,g,boxes,rotations=tuple(range(turns)))
        cfg=self.plans[arm]
        with scoring_only():out=v.deploy.assemble(i,boxes,q,cfg['geometry'])
        return v.deploy.calibrated(out,cfg),len(boxes)
    def large(self,g,i):
        try:
            fd.boxes_for=self.boxes
            return self.ref.scale.get(g,i,p.OLD),self.ref.scale.get(g,i,p.LOW)
        finally:fd.boxes_for=ORIGINAL
    @torch.inference_mode()
    def infer(self,g,i,key):
        arm,_,_,_,graph=SPECS[key]
        if not graph:
            self.ref.net.recipe=self.plans[arm]
            return self.ref(g,i)
        boxes,q=self.candidates(g,arm)
        base,_=self.segment(g,i,boxes,q,key)
        old,low=self.large(g,i)
        return p.route.merge(i,base,old,low,'extra')
    @torch.inference_mode()
    def prime(self,keys):
        for arm in sorted({SPECS[k][0] for k in keys if SPECS[k][-1]}):
            g=np.zeros((800,800),np.uint8)
            self.boxes(self.model.detectors,g,arm)
            for sides in (p.OLD,p.LOW):self.boxes([self.ref.scale.det],g,(sides,4))
        for head in sorted({SPECS[k][1] for k in keys if SPECS[k][-1]}):
            for n in (1,2,4,8,16,32,64):
                if n>64 or n<min(SPECS[k][2] for k in keys if SPECS[k][1]==head):continue
                x=torch.zeros((n,5,160,160),device='cuda').contiguous(memory_format=torch.channels_last)
                self.graphs[head](x)
        sync()
