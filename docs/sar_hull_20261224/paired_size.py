"""Fixed-prediction, source-cluster intervals for HRSID COCO large-mask AP.
Keep negative images. Each IoU threshold has a distinct area-ignore mask.
"""
import argparse,sys
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from copy import deepcopy
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate_hull import read,save,digest,document,weights
from assess import COCO,COCOeval,ap_draws

def release(db,obs,group,mult,gt_counts):
    ids=sorted(obs)
    with redirect_stdout(StringIO()):
        ref=COCO();ref.dataset=deepcopy(db);ref.createIndex()
        dt=ref.loadRes([r for i in ids for r in obs[i]])
        ce=COCOeval(ref,dt,'segm');ce.params.imgIds=ids;ce.params.catIds=[1]
        ce.evaluate();ce.accumulate();ce.summarize()
    parts=[r for r in ce.evalImgs if r is not None and r['aRng']==ce.params.areaRng[-1]]
    assert sum((~r['gtIgnore'].astype(bool)).sum() for r in parts)==76
    rank=np.argsort(-np.concatenate([r['dtScores'] for r in parts]),kind='stable')
    hits=np.concatenate([r['dtMatches']>0 for r in parts],axis=1)[:,rank]
    ignore=np.concatenate([r['dtIgnore'] for r in parts],axis=1)[:,rank]
    source=np.concatenate([np.full(len(r['dtScores']),group[r['image_id']],np.int32) for r in parts])[rank]
    den=mult@gt_counts
    out=np.mean([ap_draws(h[~i],source[~i],mult,den) for h,i in zip(hits,ignore)],axis=0)
    assert abs(out[0]-100*ce.stats[5])<1e-7
    return out

def run(a):
    record=read(HERE/'results/hrs_test.json')
    label=a.root/'annotations/test2017.json'
    assert digest(label)==record['labels']
    db=read(label);db['info']={}
    for i in db['images']:i['acquisition_group']=i['file_name'].split('_')[0]
    group,draws,_=weights(db,1500)
    groups=draws.shape[1]
    ship_counts=np.bincount([group[r['image_id']] for r in db['annotations'] if r['area']>=9216],minlength=groups)
    assert ship_counts.sum()==76 and np.count_nonzero(ship_counts)==7 and groups==136
    valid=draws@ship_counts>0
    # Leave each contributing prefix out in turn, retaining all negative sources.
    delete=np.ones((7,groups),dtype='int64')
    delete[np.arange(7),np.flatnonzero(ship_counts)]=0
    multi=np.vstack([draws[valid],delete])
    scores={}
    for k in ['base','chosen']:
        f=a.old/'test_pair/size.jsonl' if k=='base' else a.cache/'fused/chosen.jsonl'
        assert digest(f)==record['hashes'][k]
        scores[k]=release(db,document(f),group,multi,ship_counts)
        assert abs(scores[k][0]-record['results'][k]['metrics']['APl'])<1e-7
    d=scores['chosen']-scores['base']
    res=dict(source=digest(Path(__file__)),results=digest(HERE/'results/hrs_test.json'),
        groups=groups,large_groups=7,large_instances=76,valid_draws=int(valid.sum())-1,
        skipped_draws=int((~valid).sum()),delta=float(d[0]),interval95=np.quantile(d[1:-7],[.025,.975]).tolist(),
        leave_one_positive_source_out=d[-7:].tolist(),n_positive=int(np.count_nonzero(d[-7:]>0)))
    save(a.out,res);print(res)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','old','root','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
