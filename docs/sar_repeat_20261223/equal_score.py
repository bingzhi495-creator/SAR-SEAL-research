"""Estimate paired AP at matched training-set size on exactly 166 shared test images."""
import argparse,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import records
from records import read,digest,save,own,truth,paired,weights,rawstats,loadpred
from summary import measures,stats

def main(a):
    # Explicitly register a fourth split in this process only. Reuse all source checks.
    previous=records.protocol
    def split(name):
        return HERE/'results/split_equal.json' if name=='equal' else previous(name)
    records.protocol=split
    previous_root=records.mainroot
    records.mainroot=lambda args,d,i: args.local if d=='equal' else previous_root(args,d,i)
    db=paired(a);eq=truth(a,'equal')
    for k in ('images','annotations'):
        assert sorted(eq[k],key=lambda r:r['id'])==sorted(db[k],key=lambda r:r['id'])
    boot=weights(db,1500)
    assert boot[1].shape==(1501,25)
    graphs={};samples={};control=[]
    for d in ('scene','rsdd','equal'):
        full=truth(a,d)
        scores=[];xx=[]
        for i in range(3):
            fit,account=own(a,d,i)
            preds=loadpred(fit,full,'cal')
            table,z=rawstats(a,d,db,preds,boot)
            if d=='equal':control.append(dict(account=account,**table))
            else:
                lock=read(HERE/'results'/('ours_'+d+'_'+str(i)+'.json'))
                assert lock['run']==account and lock['paired166']==table
            scores.append(table);xx.append(z)
        graphs[d]=dict(metrics=measures([r['metrics'] for r in scores]),
            subgroups={k:measures([r['subgroups'][k] for r in scores]) for k in scores[0]['subgroups']})
        print(d,graphs[d]['metrics']['AP'],flush=True)
        samples[d]=np.stack(xx)
    differences={}
    for left,right in [('scene','equal'),('equal','rsdd'),('scene','rsdd')]:
        z=samples[left]-samples[right]
        d=stats(z[:,0].tolist())
        interval=np.quantile(z.mean(0)[1:],[.025,.975]).tolist()
        differences[left+'_minus_'+right]=dict(difference=d,interval95=interval)
        print(left,right,d,interval,flush=True)
    assert np.allclose((samples['scene']-samples['equal'])+(samples['equal']-samples['rsdd']),samples['scene']-samples['rsdd'])
    save(a.out,dict(data=digest(split('equal')),plan=digest(HERE/'EQUAL_PLAN.md'),scope='paired166',
        groups=25,draws=1500,seed=20261223,images=166,instances=193,source=digest(Path(__file__)),
        records=digest(HERE/'records.py'),scoring=digest(HERE/'summary.py'),control=control,results=graphs,contrasts=differences))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','base','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
