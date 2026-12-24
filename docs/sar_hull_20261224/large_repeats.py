"""Sensitivity of the fixed three-model mean large AP difference to HRSID source sampling."""
from pathlib import Path
import sys,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from paired_size import read,digest,save,weights,release,document

def run(a):
    report=read(HERE/'results/repeat_hrs.json')
    path=a.root/'annotations/test2017.json'
    assert digest(path)==read(HERE/'results/hrs_test.json')['labels']
    db=read(path);db['info']={}
    for i in db['images']:i['acquisition_group']=i['file_name'].split('_')[0]
    g,w,_=weights(db,1500)
    ng=w.shape[1]
    count=np.bincount([g[r['image_id']] for r in db['annotations'] if r['area']>=9216],minlength=ng)
    assert count.sum()==76 and np.count_nonzero(count)==7
    keep=w@count>0
    delete=np.ones((7,ng),dtype='int64')
    delete[np.arange(7),np.flatnonzero(count)]=0
    draws=np.vstack((w[keep],delete))
    def score(p,key):
        assert digest(p)==report['hashes'][key]
        return release(db,document(p),g,draws,count)
    reference=score(a.old/'test_pair/size.jsonl','0_base')
    rows=[]
    for i in range(3):
        f=(a.cache/('r'+str(i))/'hrs_test' if i else a.cache/'fused')/'chosen.jsonl'
        rows.append(score(f,str(i)+'_chosen')-reference)
    dif=np.mean(rows,axis=0)
    delta=report['results']['chosen']['APl']['mean']-report['results']['base']['APl']['mean']
    assert abs(dif[0]-delta)<1e-7
    assert abs(rows[0][0]-read(HERE/'results/large_interval.json')['delta'])<1e-7
    result=dict(source=digest(Path(__file__)),scores=digest(HERE/'results/repeat_hrs.json'),
       valid_draws=int(keep.sum())-1,delta=float(dif[0]),by_run=[float(q[0]) for q in rows],
       interval95=np.quantile(dif[1:-7],[.025,.975]).tolist(),omitting_one_source=dif[-7:].tolist())
    save(a.out,result)
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','cache','old','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
