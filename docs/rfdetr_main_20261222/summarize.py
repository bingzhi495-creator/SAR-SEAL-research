"""Cross-check native exports, training receipts and fixed-prediction contrasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def summarize(a):
    seeds=[5202,5203]
    pairs=[]
    reports={}
    names=None
    for seed in seeds:
        loc=a.work/str(seed)/a.group
        ref=read(loc/'scores.json')
        training=read(loc/'train.json')
        exported=read(loc/'dev/export.json')
        assert set(exported['arms'])==set(ref) and exported['images']==705 and exported['split']=='dev'
        assert seed==training['seed']==exported['seed']
        assert training['steps']==(training['limit']+3)//4
        assert all(v['grad1']>0 and v['grad2']>0 and v['active'] for v in training['arms'].values())
        if names is None:
            names=sorted(ref)
        assert names==sorted(ref)
        for tag in names:
            key=f'{seed}/{tag}'
            assert exported['arms'][tag]['detections']==ref[tag]['detections']
            assert exported['arms'][tag]['sha256']==ref[tag]['sha256']
            pairs.append((key,loc/'dev'/tag/score.m.STOCK))
        if 'quality_sha256' in exported:
            assert exported['quality_sha256']==sha256((loc/'dev/quality_PRIVATE.json').read_bytes()).hexdigest()
        reports[str(seed)]=dict(train=training,export=exported,scores=ref)
    for attr in ('order','init','lr','limit','mode','matched','steps','quality_lr'):
        assert reports['5202']['train'].get(attr)==reports['5203']['train'].get(attr),attr
    print('checking',a.group,len(pairs),flush=True)
    with ProcessPoolExecutor(a.workers,initializer=score.initialize,initargs=(a.root,1000,20261222)) as pool:
        data=dict(pool.map(score.evaluate,pairs))
    rows=[]
    for tag in names:
        result=dict(group=a.group,arm=tag)
        for s in seeds:
            record=reports[str(s)]['scores'][tag]
            check=data[f'{s}/{tag}']
            assert check['sha256']==record['sha256']
            assert np.allclose(check['samples'][0],[record['metrics'][k] for k in score.PAIRED_METRICS],rtol=0,atol=1.e-9)
            result[f'AP{s}']=record['metrics']['AP']
        for metric in reports['5202']['scores'][tag]['metrics']:
            result[metric]=np.mean([reports[str(s)]['scores'][tag]['metrics'][metric] for s in seeds])
        rows.append(result)
    rows.sort(key=lambda d:-d['AP'])
    compare={}
    controls=['base']
    if a.group=='main':
        controls+=['d1-conv','neck-conv','q2-mlp','m1-conv']
    elif a.group=='sample':
        controls+=['a2-plain','a2-psO','a4-plain','neck-conv+q4-grid+post-gray']
    elif a.group=='offset':
        controls+=['a2-plainO','a2-lieO','a2-psO']
    else:
        controls+=['last','gray','bypass','last_plain50','last_avg50','gray_avg50','base_plain50',
                   'last_plain25','base_plain25','lie_plain25','lie_plain50','last_avg25']
    for row in rows:
        tag=row['arm']
        for ref in controls:
            if ref not in names:
                continue
            ds=[data[f'{s}/{tag}']['samples']-data[f'{s}/{ref}']['samples'] for s in seeds]
            interval=score.intervals(np.mean(ds,axis=0))
            if ref=='base':
                row.update(delta=interval['AP']['delta'],lo=interval['AP']['p025'],hi=interval['AP']['p975'])
            if ref!=tag:
                compare[tag+' vs '+ref]=interval
    report=dict(group=a.group,split='DEV705',images=705,annotations=1782,
                groups=data[pairs[0][0]]['groups'],draws=1000,bootstrap_seed=20261222,
                all_ap_checks=True,selected_on_dev=True,results=rows,paired=compare,receipts=reports)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/(a.group+'.json')).open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    with (a.out/(a.group+'.csv')).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows[0])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','work','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',required=True)
    p.add_argument('--workers',type=int,default=4)
    summarize(p.parse_args())
