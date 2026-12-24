"""Synchronized latency comparison and single-image application of the same code."""
from pathlib import Path
import sys,hashlib,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settings import HERE,STUDY,PROFILES,config,PIN
sys.path.insert(0,str(STUDY))
import predictor as p
from predictor import read,save,digest,RES,F,v,Predictor
import numpy as np,torch,cv2

def run(a):
    v.deploy.setup()
    assert digest(RES/'followup.json')==PIN
    lock=read(RES/'followup.json')
    assert config('pair')==lock['runs']['extra']
    assert digest(STUDY/'predictor.py')==read(RES/'online_check.json')['predictor']
    q=p.verify(RES/'selection.json',lock['previous'])
    a.plan=F/'results/plan.json';a.pin=q['plan']
    plan=v.deploy.checks(a)
    def build(k):return Predictor(a,config(k),plan['models'][k])
    if a.image:
        g=cv2.imdecode(np.fromfile(a.image,'u1'),0)
        assert g is not None and g.shape==(800,800)
        save(a.out,build(a.arm)(g,0));return
    models={k:build(k) for k in PROFILES}
    arc=v.Archive(a.root)
    names=list(v.roster(a.root,a.work,'val').items())
    idx=np.linspace(0,len(names)-1,72).astype(int)
    h=hashlib.sha256(idx.astype('<i4').tobytes()).hexdigest()
    assert h==read(RES/'speed.json')['samples']
    times={k:[] for k in models}
    for j,u in enumerate(idx):
        iid,name=names[u];g=arc.image(name)
        for k in PROFILES[j%4:]+PROFILES[:j%4]:
            torch.cuda.synchronize();start=time.perf_counter()
            rows=models[k](g,iid)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            assert len(rows)<=100 and all(z['image_id']==iid and 0<=z['score']<=1 for z in rows)
            if j>=8:times[k].append(elapsed)
        if (j+1)%12==0:print(j+1,flush=True)
    arc.close()
    result={}
    for k,t in times.items():
        assert len(t)==64
        result[k]=dict(fps=64/sum(t),mean_ms=sum(t)*1000/64,median_ms=float(np.median(t))*1000,
                       p95_ms=float(np.percentile(t,95))*1000,params=models[k].params)
    save(a.out,dict(results=result,samples=h,batch=1,device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),warmup=8,measured=64,order='cyclic',
        source=digest(Path(__file__)),settings=digest(HERE/'settings.py'),runs=PIN,plan=a.pin))
    print(result)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    for k in ('night','bank','model','cache','root','work','out','image'):
        parser.add_argument('--'+k,type=Path,required=k not in ('image','work','root'))
    parser.add_argument('--arm',choices=PROFILES,default='mono')
    run(parser.parse_args())
