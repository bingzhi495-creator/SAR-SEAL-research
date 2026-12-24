"""Interleave actual end-to-end inference on fixed 64 images, after warmup."""
import sys,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import Engine,SPECS,torch,np,sync,read,digest,save
from timing_base import inputs,args

def run(a):
    keys=list(SPECS)
    net=Engine(a,keys)
    data,sample=inputs(a)
    tic=sync()
    net.prime(keys)
    setup_sec=sync()-tic
    print('Captured',round(setup_sec,2),round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    times={k:[] for k in keys};checks=[]
    for j,(i,g) in enumerate(data):
        rows={}
        for k in keys[j%len(keys):]+keys[:j%len(keys)]:
            t=sync();rows[k]=net.infer(g,i,k);elapsed=sync()-t
            assert len(rows[k])<=100 and all(v['image_id']==i and 0<=v['score']<=1 for v in rows[k])
            if j>=8:times[k].append(elapsed)
        pair=list(zip(rows['base'],rows['graph']))
        checks.append((len(rows['base']),len(rows['graph']),sum(x['segmentation']==y['segmentation'] for x,y in pair),
                       max((abs(x['score']-y['score']) for x,y in pair),default=0.)))
        if (j+1)%8==0:print(j+1,'mean_ms',{k:round(np.mean(t)*1000,1) for k,t in times.items() if t},'matched',sum(x[2] for x in checks),flush=True)
    summary={}
    for k,t in times.items():
        assert len(t)==64
        summary[k]=dict(fps=64/sum(t),params=net.params(k),median_ms=float(np.median(t))*1000,
                mean_ms=sum(t)*1000/64,p95_ms=float(np.percentile(t,95))*1000)
    match=dict(ref=sum(x[0] for x in checks),graph=sum(x[1] for x in checks),identical=sum(x[2] for x in checks),
          max_ordered_score_delta=max(x[3] for x in checks))
    save(a.out,dict(source=digest(Path(__file__)),engine=digest(HERE/'engine.py'),validation=sample,
        train=digest(HERE/'results/training.json'),timing=digest(HERE/'timing_base.py'),specs=SPECS,
        batch=1,device=torch.cuda.get_device_name(),torch=str(torch.__version__),warmup=8,images=64,
        graph_init_all_seconds=setup_sec,comparison_72=match,results=summary))
    print('DONE',match)
if __name__=='__main__':run(args().parse_args())
