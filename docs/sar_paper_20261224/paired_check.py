"""Paired resampling of the three frozen main pipelines on the same 136 HRSID groups."""
from pathlib import Path
import sys, json, argparse
import numpy as np
HERE=Path(__file__).resolve().parent
LIGHT=HERE.parent/'sar_light_20261224'
sys.path[:0]=[str(LIGHT)]
from score_replay import audit
from assess_runs import args,read,digest,sources,route,ev
R=LIGHT/'results'
def run(a):
    assert a.data=='hrs' and a.split=='test'
    _,doc=audit('test')
    db,_,_,_,pin=ev.get(a)
    seeds=read(R/('test%d.json'%a.rep))
    assert seeds['labels']==pin and seeds['predictions']==digest(R/'test_pred.json')
    extra,low,s=sources(a,a.rep,True)
    assert s['gray']==doc['gray']
    groups,w,den=ev.weights(db,1500)
    assert w.shape==(1501,136) and len(groups)==1962
    samples={}
    for k in ('graph','half_trim','quick'):
        f=a.private/'test'/(k+'.jsonl')
        assert digest(f)==doc['hashes'][k]
        m=ev.document(f)
        assert m.keys()==extra.keys()==low.keys()
        pred={i:route.merge(i,b,extra[i],low[i],'extra') for i,b in m.items()}
        q,arr=ev.evaluate(db,pred,(groups,w,den))
        assert abs(q['AP']-arr[0])<1.e-7 and abs(q['AP']-seeds['results'][k]['AP'])<1.e-7
        samples[k]=arr
        print(k,q['AP'],flush=True)
    with a.out.open('xb') as f:
        np.savez(f,**samples,source=digest(Path(__file__)),rep=a.rep,ref=digest(R/('test%d.json'%a.rep)))
def aggregate(folder):
    files=[np.load(folder/('rep%d.npz'%i),allow_pickle=False) for i in range(3)]
    for i,f in enumerate(files):
        assert int(f['rep'])==i and str(f['source'])==digest(Path(__file__))
        assert str(f['ref'])==digest(R/('test%d.json'%i))
    output=dict(draws=1500,prefixes=136,seed=20261223,fixed_large_repeats=3,
                reference='graph',unit='Mask AP points',source=digest(Path(__file__)),
                evaluator=digest(HERE.parent/'sar_transfer_20261223/assess.py'),refs=[str(f['ref']) for f in files])
    for k in ['half_trim','quick']:
        d=np.mean([f[k]-f['graph'] for f in files],0)
        output[k]=dict(mean_delta=float(d[0]),percentile95=np.quantile(d[1:],[.025,.975]).tolist())
    print(output)
    payload=json.dumps(output,allow_nan=False,indent=2)+'\n'
    path=HERE/'paired_check.json'
    if path.exists():assert path.read_bytes()==payload.encode()
    else:path.write_bytes(payload.encode())
if __name__=='__main__':
    if sys.argv[1]=='aggregate':aggregate(Path(sys.argv[2]))
    else:
        p=args();p.add_argument('--rep',type=int,choices=range(3));p.add_argument('--private',type=Path,required=True)
        run(p.parse_args())
