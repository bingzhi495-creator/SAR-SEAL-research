"""Extra whole-frame evidence and an uncached forward pass for long ships."""
from pathlib import Path
import sys, argparse, json, time, hashlib
HERE=Path(__file__).resolve().parent
H=HERE.parent/'sar_hull_20261224'
sys.path[:0]=[str(HERE),str(H)]
import vessels as v
import torch
from data import read,digest,save
LOW=(256,320)
OLD=(384,512)

def parser():
    p=argparse.ArgumentParser()
    for k in ('cache','root','work','bank','model','night','run','manifest','old','metadata'):
        p.add_argument('--'+k,type=Path,required=True)
    return p

class Scale:
    def __init__(self,a,cfg,i):
        folder=a.cache if not i else a.cache/('r%d'%i)
        pins=read(H/'results/training.json') if not i else read(H/'results/repeat_hrs.json')['replay'][str(i)]['training']
        self.det,dp=v.weights(folder/'wide',cfg.detectors[0],'det')
        self.mask,mp=v.weights(folder/'longmask',cfg.heads[0],'mask')
        assert dp==pins['wide']['weights'] and mp==pins['longmask']['weights']
        self.pins=[dp,mp]
        self.params=sum(t.numel() for m in [self.det,self.mask] for t in m.parameters())
    @torch.inference_mode()
    def get(self,g,iid,sides):
        boxes=v.fast_detector.boxes_for([self.det],g,(sides,4))
        keep=[r for r in boxes if max(r[2]-r[0],r[3]-r[1])>=110 and (r[2]-r[0])*(r[3]-r[1])>=5500][:16]
        if not keep:return []
        chips=list(v.fields.examples(g,keep,160,.93))
        batch,grid=v.fast_masks._rotated_batch(chips,(0,1,2,3),'cuda')
        p,q=v.fast_masks._infer([self.mask],batch,(0,1,2,3))
        out=[v.decode(iid,b,grid[j],p[j],q[j]) for j,b in enumerate(keep)]
        return [r for r in out if r]

def run(a):
    v.deploy.setup()
    tbl=v.roster(a.root,a.work,a.split,a.manifest)
    arc=v.Archive(a.root)
    model=v.Network(a,'mono')
    for rep in a.rep:
        out=a.run/('%s%d'%(a.split,rep))
        out.mkdir()
        net=Scale(a,model,rep)
        h=hashlib.sha256()
        count=0
        t=time.perf_counter()
        with (out/'low.jsonl').open('x') as f:
            for j,(iid,name) in enumerate(tbl.items()):
                gray=arc.image(name);h.update(gray.tobytes())
                extra=net.get(gray,iid,LOW)
                count+=len(extra)
                f.write(json.dumps([iid,extra],allow_nan=False)+'\n')
                if (j+1)%400==0:print(rep,j+1,count,flush=True)
        x=dict(source=digest(Path(__file__)),weights=net.pins,images=len(tbl),sha=digest(out/'low.jsonl'),
               gray=h.hexdigest(),candidates=count,seconds=time.perf_counter()-t,rep=rep,split=a.split)
        save(out/'receipt.json',x)
        print(x,flush=True)
    arc.close()

if __name__=='__main__':
    p=parser()
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--rep',type=int,nargs='+',default=[0],choices=[0,1,2])
    run(p.parse_args())
