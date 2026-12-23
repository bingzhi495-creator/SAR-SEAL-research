"""Self-contained single-image inference. Neither RF weights nor stored proposals are inputs."""
from pathlib import Path
import argparse,sys,time,hashlib
import torch,cv2,numpy as np
from pycocotools import mask
HERE=Path(__file__).resolve().parent
RES=HERE/'results'
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'sar_gain_20261223'))
import raster,discovery,query_net,query_data,query_masks,scale101
from query_data import read,digest,save,Archive,roster
from raster import ship,boundary,fields
import assemble,refined as h

def cuda(net):
    return net.eval().to('cuda',memory_format=torch.channels_last)
def load(m,p,pin):
    assert digest(p)==pin
    m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return cuda(m)
def calibrate(rows,b):
    if not rows:return []
    masks=[r['segmentation'] for r in rows]
    boxes=mask.toBbox(masks)
    area=mask.area(masks).astype(float)
    assert (area>0).all()
    scores=np.clip([r['score'] for r in rows],1e-7,1-1e-7)
    x=np.log(scores/(1-scores))
    a=np.log(np.sqrt(area)/24)
    z=np.abs(np.log(boxes[:,2]/boxes[:,3]))
    logit=np.stack([np.ones(len(rows)),x,a,np.maximum(0,a),z,a*x,z*x],1)@b
    for v,r in zip(1/(1+np.exp(-logit)),rows):r['score']=float(v)
    return sorted(rows,key=lambda r:-r['score'])

class Online:
    """Use one instance per process. The original raster assembly has process-local buffers."""
    def __init__(self,a):
        cfg=read(HERE.parent/'sar_gain_20261223/results/locked_plan.json')
        self.detectors=[cuda(discovery.original(a)),load(scale101.build('deep'),a.bank/'deep8201/ema.pt',cfg['weights']['deep8201'])]
        self.full=a.mode=='joint'
        if self.full:
            selected=read(RES/'discovery_plan.json')
            arm=selected['arm']
            net=discovery.ReferenceDetector(discovery.original(a),arm[1]=='1')
            self.detectors.append(load(net,a.disco/arm/'ema.pt',selected['weights']))
        self.heads=[cuda(ship.load(a,k)) for k in ['m_iso_8113','m_iso_8112']]
        self.edge=cuda(boundary.load(a.night/'b_edge_8302'))
        train=read(RES/'training.json')
        self.rank=[]
        for seed in query_net.SEEDS:
            k='11_'+str(seed)
            self.rank.append(load(query_net.CandidateQuery('11'),a.model/(k+'.pt'),train['runs'][k]['weights']))
        self.beta=np.array(read(RES/('cal_'+a.mode+'.json'))['methods']['size']['full'])
        self.parameters=sum(p.numel() for n in self.detectors+self.heads+[self.edge]+self.rank for p in n.parameters())
    @torch.inference_mode()
    def __call__(self,gray,iid=0):
        assert gray.shape==(800,800) and gray.dtype==np.uint8
        inf=discovery.base.inference
        views=[]
        for j,model in enumerate(self.detectors):
            sizes=(512,800) if j==2 else (800,1024,1280,640)
            rows=inf.fuse(list(inf.detect_views(model,gray,sizes,4).values()))
            for v in rows:
                v[2]=min(800.,v[2]+1.);v[3]=min(800.,v[3]+1.)
            views.append(rows)
        boxes=assemble.merge(views,[1.]*len(views),.02)
        if not boxes:return []
        n=len(boxes)
        data={k:torch.from_numpy(v).to('cuda') for k,v in zip(('image','geom','neighbors','relation','valid'),
                query_data.features(gray,np.array(boxes,'f')))}
        p=np.mean([query_net.infer(m,data) for m in self.rank],axis=0)
        h.arms=['main_quality']
        query_masks.matrix={'pred':('main_quality',2,p,.60)}
        h.fields=np.empty((n,2,160,160),np.float16)
        h.geo=np.empty((n,3),'f');h.quality=np.empty((n,11),'f')
        h.native=np.empty((n,2,128,128),np.float16)
        h.orig=np.empty((n,2),np.int64)
        examples=list(fields.examples(gray,boxes,160,.93))
        for i in range(0,n,32):
            end=min(n,i+32)
            batch=[fields.apply(m,examples[i:end],160,4) for m in self.heads]
            h.fields[i:end]=np.mean([t[0] for t in batch],axis=0,dtype=np.float32)
            h.quality[i:end]=np.mean([t[1] for t in batch],axis=0,dtype=np.float32)
            h.geo[i:end]=batch[0][2]
            items=[]
            for j in range(i,end):
                box=boxes[j]
                pos=np.rint((np.asarray(box[:2])+box[2:4])*.5-64).astype(int)
                h.orig[j]=pos
                z=h.geo[j].copy();z[:2]-=pos
                items.append((boundary.native(gray,pos),boundary.sample_fields(h.fields[j],z)))
            h.native[i:end]=boundary.predict(self.edge,items)
        import json
        rows=json.loads(query_masks.one((iid,0,boxes))['pred'])['coco']
        return calibrate(rows,self.beta)

def run(a):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.52)
    model=Online(a)
    if a.image:
        gray=cv2.imdecode(np.fromfile(a.image,np.uint8),cv2.IMREAD_GRAYSCALE)
        save(a.out,model(gray))
        return
    files=list(roster(a.root,a.work,'val').items())
    positions=np.linspace(0,len(files)-1,72).astype(int)
    pin=hashlib.sha256(positions.astype('<i4').tobytes()).hexdigest()
    assert pin==read(HERE.parent/'sar_compare_20261223/results/speed.json')['systems']['deep_pair']['sample_sha256']
    data=Archive(a.root)
    times=[];rows=[]
    try:
        for k,j in enumerate(positions):
            iid,name=files[j]
            img=data.image(name)
            torch.cuda.synchronize()
            start=time.perf_counter()
            pred=model(img,iid)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            if k>=8:
                assert len(pred)<=100 and all(0<=v['score']<=1 for v in pred)
                times.append(elapsed);rows.append((iid,pred))
            if k%12==11:print(k+1,round(sum(times),2),flush=True)
    finally:data.close()
    # Only after all timings, compare the highest-scoring mask to raw uncalibrated archives.
    metrics={}
    if a.reference:
        ref=read(a.reference/'receipt.json')['systems'][a.mode]
        assert digest(a.reference/(a.mode+'.json'))==ref['coco']
        predictions={}
        for r in read(a.reference/(a.mode+'.json')):predictions.setdefault(r['image_id'],[]).append(r)
        ious=[];same=0
        for iid,out in rows:
            off=calibrate(predictions.get(iid,[]),model.beta)
            same+=int(len(off)==len(out))
            if out and off:ious.append(float(mask.iou([out[0]['segmentation']],[off[0]['segmentation']],[0])[0,0]))
        metrics=dict(both_nonempty=len(ious),same_count=same,mean_top_iou=np.mean(ious))
    assert len(times)==64
    r=dict(mode=a.mode,parameters=model.parameters,linear_coefficients=len(model.beta),source=digest(Path(__file__)),
           sample_sha256=pin,images=64,warmup=8,batch=1,fps=1/np.mean(times),mean_ms=1000*np.mean(times),
           median_ms=1000*np.median(times),p95_ms=1000*np.percentile(times,95),
           peak_mib=torch.cuda.max_memory_allocated()/2**20,device=torch.cuda.get_device_name(),torch=str(torch.__version__),check=metrics)
    save(a.out,r);print('VERIFIED',r)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('night','bank','model','out','disco','image','root','work','reference'):
        cli.add_argument('--'+k,type=Path,required=k in ('night','bank','model','out'))
    cli.add_argument('--mode',choices=['query','joint'],required=True)
    run(cli.parse_args())
