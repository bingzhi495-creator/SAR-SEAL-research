"""Profile the deployed HRSID profiles, without reusing per-image outputs."""
import sys, time, argparse, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
PR=HERE.parent/'sar_priority_20261224'
sys.path[:0]=[str(PR),str(PR/'balance')]
from settings import config,PIN
import predictor as p
from predictor import cv2,torch,np,read,save,digest,F,v,RES,Predictor
N=v.deploy.network
def args():
    cli=argparse.ArgumentParser()
    for key in ('root','work','cache','model','bank','night','private','prior','manifest','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    return cli

def setup(a):
    v.deploy.setup()
    assert digest(RES/'followup.json')==PIN
    q=p.verify(RES/'selection.json',read(RES/'followup.json')['previous'])
    a.plan=F/'results/plan.json';a.pin=q['plan']
    return v.deploy.checks(a)['models']
def inputs(a):
    arc=v.Archive(a.root);tbl=list(v.roster(a.root,a.work,'val').items())
    idx=np.linspace(0,len(tbl)-1,72).astype(int)
    samples=hashlib.sha256(idx.astype('<i4').tobytes()).hexdigest()
    assert samples==read(PR/'balance/results/time.json')['samples']
    imgs=[(tbl[i][0],arc.image(tbl[i][1])) for i in idx];arc.close()
    return imgs,samples
def sync():
    torch.cuda.synchronize()
    return time.perf_counter()
@torch.inference_mode()
def profile(net,i,g):
    model=net.net.model
    timing=[]
    tic=sync()
    boxes,probs=model.extract(g,net.net.recipe['profile'],timing)
    t=sync()
    if not timing:timing=[[t-tic,0.,0.]]
    base=v.deploy.calibrated(v.deploy.assemble(i,boxes,probs,net.net.recipe['geometry']),net.net.recipe)
    t1=sync()
    old=net.scale.get(g,i,p.OLD)
    t2=sync()
    low=net.scale.get(g,i,p.LOW)
    t3=sync()
    out=p.route.merge(i,base,old,low,'extra')
    end=sync()
    return out,list(timing[0])+[t1-t,t2-t1,t3-t2,end-t3,end-tic],len(boxes)
def run(a):
    plans=setup(a)
    imgs,ss=inputs(a)
    result={}
    for arm in ['dual2','native']:
        net=Predictor(a,config(arm),plans[arm])
        times=[];ns=[]
        for j,(i,g) in enumerate(imgs):
            pred,t,n=profile(net,i,g)
            assert len(pred)<=100
            if j>=8:times.append(t);ns.append(n)
        keys=['detector','query','segmentation_and_edge','postprocess','large384_512','large256_320','fusion','total']
        z=dict(zip(keys,(np.mean(times,0)*1000).tolist()))
        r=dict(mean_ms=z,mean_candidates=float(np.mean(ns)),p95_candidates=float(np.percentile(ns,95)))
        result[arm]=r
        print(arm,r,flush=True)
    save(a.out,dict(source=digest(Path(__file__)),plan=a.pin,validation=ss,images=64,warmup=8,profiles=result))
if __name__=='__main__':run(args().parse_args())
