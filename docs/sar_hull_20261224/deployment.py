"""Locked single-image predictors and interleaved speed tests without cached predictions."""
import sys,argparse,time,hashlib
from pathlib import Path
import numpy as np,cv2,torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import vessels as v
import ssdd as s
sys.path.insert(0,str(HERE))
import fusion as f
assert Path(f.__file__).resolve()==HERE/'fusion.py'
from data import digest,read,save,roster,Archive

class Hull:
    def __init__(self,a,plan,lock):
        self.ref=v.deploy.Inference(a,plan['models']['pair'],True)
        spec=lock['hrs']['chosen']
        assert spec['key']=='wide_longmask'
        self.spec=spec
        q=self.ref.model
        self.det,p=v.weights(a.cache/'wide',q.detectors[0],'det')
        self.mask,r=v.weights(a.cache/'longmask',q.heads[0],'mask')
        tr=read(HERE/'results/training.json')
        assert p==tr['wide']['weights'] and r==tr['longmask']['weights']
        self.parameters=[q.parameters,q.parameters+sum(z.numel() for m in (self.det,self.mask) for z in m.parameters())]

    @torch.inference_mode()
    def __call__(self,gray,iid,use=True):
        base=self.ref(gray,iid)
        if not use:return base
        boxes=v.fast_detector.boxes_for([self.det],gray,((384,512),4))
        keep=[]
        for b in boxes:
            w,h=b[2]-b[0],b[3]-b[1]
            if max(w,h)>=110 and w*h>=5500:keep.append(b)
        keep=keep[:16]
        if not keep:return base
        pixels=list(v.fields.examples(gray,keep,160,.93))
        batch,geo=v.fast_masks._rotated_batch(pixels,(0,1,2,3),'cuda')
        p,q=v.fast_masks._infer([self.mask],batch,(0,1,2,3))
        rows=[v.decode(iid,b,geo[j],p[j],q[j]) for j,b in enumerate(keep)]
        return f.combine(iid,base,[r for r in rows if r],self.spec['level'],self.spec['boost'])

class Domain:
    def __init__(self,a,plan,lock):
        self.cfg=plan['models']['native']
        self.net=v.deploy.Inference(a,self.cfg,False)
        n=self.net.model
        assert lock['ssdd_selected']=='weak_base'
        self.det=[s.branch(a,k,'det',n.detectors[0])[0] for k in ('base','weak')]
        self.mask=s.branch(a,'base','mask',n.heads[0])[0]
        n.heads[0]=self.mask
        self.parameters=[n.parameters,n.parameters]
    @torch.inference_mode()
    def __call__(self,gray,iid,use=True):
        self.net.model.detectors[0]=self.det[int(use)]
        canvas,info=s.t.transform(gray,'unit')
        rows=self.net(canvas,iid)
        mapped,kept=s.t.restore(rows,info)
        scores={id(v['segmentation']):v['score'] for v in s.deploy.calibrated(rows,self.cfg)}
        result=[dict(v,score=scores[id(rows[k]['segmentation'])]) for v,k in zip(mapped,kept)]
        return sorted(result,key=lambda t:-t['score'])

def run(a):
    v.deploy.setup()
    a.plan=s.t.EFF/'results/plan.json';a.pin=s.t.PLAN
    plan=v.deploy.checks(a)
    lock=read(HERE/'results/lock.json')
    for src,pin in lock['sources'].items():assert digest(HERE/src)==pin
    for src,pin in lock['validation'].items():assert digest(HERE/'results'/src)==pin
    cls=Hull if a.data=='hrs' else Domain
    net=cls(a,plan,lock)
    if a.image:
        gray=cv2.imdecode(np.fromfile(a.image,'u1'),0)
        if cls==Hull:assert gray.shape==(800,800)
        save(a.out,net(gray,0));return
    if cls==Hull:
        arc=Archive(a.root)
        names=list(roster(a.root,a.work,'val').items())
        image=arc.image
    else:
        names=[(r['id'],r['file_name']) for r in read(a.dataset/'val_images.json')]
        image=lambda key:cv2.imdecode(np.frombuffer((a.dataset/'images'/key).read_bytes(),'u1'),0)
    idx=np.linspace(0,len(names)-1,72).astype(int)
    sample=hashlib.sha256(idx.astype('<i4').tobytes()).hexdigest()
    seq={'base':[],'chosen':[]};outcomes={'base':[],'chosen':[]}
    for j,k in enumerate(idx):
        iid,name=names[k];gray=image(name)
        for use in ([False,True] if j%2==0 else [True,False]):
            label='chosen' if use else 'base'
            torch.cuda.synchronize();start=time.perf_counter()
            rows=net(gray,iid,use)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            assert len(rows)<=100 and all(0<=r['score']<=1 for r in rows)
            if j>=8:
                seq[label].append(elapsed)
                outcomes[label].append(len(rows))
        if (j+1)%16==0:print(j+1,flush=True)
    if cls==Hull:arc.close()
    sums={}
    for j,(k,t) in enumerate(seq.items()):
        assert len(t)==64
        sums[k]=dict(params=net.parameters[j],fps=64/sum(t),median_ms=1000*np.median(t),
                     p95_ms=1000*np.percentile(t,95),seconds=sum(t),outputs=sum(outcomes[k]))
    report=dict(source=digest(Path(__file__)),plan=digest(HERE/'results/lock.json'),samples=sample,
        input=a.data,results=sums,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        batch=1,paired_images=64,warmup=8,scope='gray uint8 to scored RLE including postprocessing, synchronized, alternating order')
    save(a.out,report)
    print(sums,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','night','model','bank','dataset','cache','previous','out','image'):
        p.add_argument('--'+k,type=Path,required=k!='image')
    p.add_argument('--data',choices=['hrs','ssdd'],required=True)
    run(p.parse_args())
