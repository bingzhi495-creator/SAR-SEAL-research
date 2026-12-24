"""Uncached online execution of the pinned HRSID recipes and interleaved timing."""
from pathlib import Path
import sys, hashlib, time, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
# Import via views first to load the upstream network's own online module.
from views import Scale, OLD, LOW, v, parser
sys.path.insert(0,str(HERE))
from freeze import verify, digest, read, save, F, H, RES
import route, torch, cv2, importlib.util
def extension(name):
    spec=importlib.util.spec_from_file_location('priority_'+name,HERE/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
modules={k:extension(k) for k in ('shore','complete')}
import numpy as np

class Predictor:
    def __init__(self,a,cfg,recipe):
        self.cfg=cfg
        self.net=v.deploy.Inference(a,recipe,True)
        self.scale=Scale(a,self.net.model,0)
        self.params=self.net.model.parameters+self.scale.params
    @torch.inference_mode()
    def __call__(self,g,iid=0):
        base=self.net(g,iid)
        mode=self.cfg['route']
        old=self.scale.get(g,iid,OLD)
        low=self.scale.get(g,iid,LOW) if route.needs_low(mode) else []
        rows=route.merge(iid,base,old,low,mode)
        for key,mod in modules.items():
            if self.cfg[key]:rows=mod.adjust(rows,g,self.cfg[key])
        return rows

def run(a):
    v.deploy.setup()
    pin=a.pin
    lock=verify(RES/'selection.json',pin)
    if a.second:
        f=RES/'followup.json'
        assert digest(f)==a.second and read(f)['previous']==pin
        assert read(f)['source']==digest(HERE/'followup.py') and read(f)['plan']==digest(HERE/'FOLLOWUP.md')
        lock.update(runs=read(f)['runs'],timing=read(f)['timing'])
    a.pin=lock['plan'];a.plan=F/'results/plan.json'
    plan=v.deploy.checks(a)
    def load(key):
        cfg=lock['runs'][key]
        return Predictor(a,cfg,plan['models'][cfg['arm']])
    if a.image:
        gray=cv2.imdecode(np.fromfile(a.image,'u1'),0)
        assert gray.shape==(800,800)
        save(a.out,load(a.variant)(gray))
        return
    keys=lock['timing']
    models={k:load(k) for k in keys}
    arc=v.Archive(a.root)
    names=list(v.roster(a.root,a.work,'val').items())
    indices=np.linspace(0,len(names)-1,72).astype(int)
    hash_idx=hashlib.sha256(indices.astype('<i4').tobytes()).hexdigest()
    assert hash_idx==read(H/'results/speed_hrs.json')['samples']
    items={k:[] for k in keys}
    for j,idx in enumerate(indices):
        iid,name=names[idx];gray=arc.image(name)
        for key in keys[j%4:]+keys[:j%4]:
            torch.cuda.synchronize();t=time.perf_counter()
            rows=models[key](gray,iid)
            torch.cuda.synchronize();sec=time.perf_counter()-t
            assert len(rows)<=100 and all(r['image_id']==iid and 0<=r['score']<=1 for r in rows)
            if j>=8:items[key].append(sec)
        if (j+1)%12==0:print(j+1,flush=True)
    arc.close()
    result={}
    for k,t in items.items():
        assert len(t)==64
        result[k]=dict(params=models[k].params,fps=64/sum(t),median_ms=float(np.median(t)*1000),
                     p95_ms=float(np.percentile(t,95)*1000),seconds=sum(t))
    save(a.out,dict(selection=pin,followup=a.second,source=digest(Path(__file__)),samples=hash_idx,device=torch.cuda.get_device_name(),
                    torch=str(torch.__version__),warmup=8,batch=1,images=64,order='cyclic',results=result))
    print(result)
if __name__=='__main__':
    p=parser();p.add_argument('--second');p.add_argument('--out',type=Path,required=True);p.add_argument('--pin',required=True)
    p.add_argument('--image',type=Path);p.add_argument('--variant',default='full',choices=['ref','full','speed','native'])
    run(p.parse_args())
