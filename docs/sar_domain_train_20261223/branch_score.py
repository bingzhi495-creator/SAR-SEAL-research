"""Compare fixed-feature counterfactuals; verify the replayed primary before scoring."""
from pathlib import Path
import sys, argparse
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_transfer_20261223'))
from assess import digest,read,save,predictions,evaluate,weights

def main(a):
    folder=a.local/('branch_'+a.domain+'_'+a.split)
    primary=a.local/(a.domain+'_'+a.split+'_both')
    rec=read(folder/'receipt.json')
    assert rec['gpu']==digest(HERE/'branches.py')
    ref=read(primary/'receipt.json')
    assert ref['supplied']==rec['weights'] and ref['jpg']==rec['jpg']
    src=a.local/a.domain/(a.split+'.json')
    assert digest(src)==read(HERE/'results'/('split_'+a.domain+'.json'))['splits'][a.split]['sha256']
    db=read(src);db['info']={}
    targets={k:p for k,_,p in predictions(folder,db)}
    base={k:p for k,_,p in predictions(primary,db)}['cal']
    assert targets['reference']==base,'Primary replay mismatch'
    boot=weights(db,1500)
    scores={};samples={}
    for k,p in targets.items():
        scores[k],samples[k]=evaluate(db,p,boot)
        print(k,round(scores[k]['AP'],3),scores[k]['FP'],scores[k]['FN'])
    pairs={}
    for k,x in samples.items():
        z=x-samples['reference']
        pairs[k]=dict(delta=z[0],interval=np.quantile(z[1:],[.025,.975]).tolist())
    best=max(pairs,key=lambda s:pairs[s]['delta'])
    confirm=a.split=='val' and pairs[best]['delta']>.5
    save(a.out,dict(domain=a.domain,split=a.split,protocol=digest(HERE/'ADDITIONAL.md'),
         source=digest(Path(__file__)),gpu=rec['gpu'],inputs=rec,primary_replay_exact=True,
         scores=scores,paired=pairs,best=best,confirm=bool(confirm)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    main(p.parse_args())
