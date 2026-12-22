"""Re-score fused DEV outputs as individual predictions, never as separate seeds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paired_runs as pair
from multiscale import read as blocks,STOCK,HISTORICAL


def read(path):
    return json.loads(path.read_bytes())


def masks(path,h):
    return {iid:Counter(d['segmentation']['counts'] for d in row)
            for iid,row in blocks(path,h).items()}


def run(a):
    original=masks(a.prior/'joint/plain50_ps30'/STOCK,HISTORICAL)
    sources={}
    cases={}
    tasks={}
    scores={}
    for tag in a.groups:
        directory=a.work/tag
        meta=read(directory/'export.json')
        refs=read(directory/'scores.json')
        assert meta['original']==HISTORICAL and meta['arms'].keys()==refs.keys()
        assert set(meta['inputs'])=={'5202','5203'}
        sources[tag]=meta['inputs']
        for s,data in meta['inputs'].items():
            p=a.work/s/data['case']
            info=read(p/'dev/export.json')
            if data['arm']=='dev':
                tr=read(p/'train.json')
                assert tr['detector_size']==624 and tr['sensor']=='grid' and tr['seed']==int(s)
                assert info['sha256']==data['sha256']
            else:
                arm=info['arms'][data['arm']]
                assert info['seed']==int(s) and info['input']==624 and info.get('alpha',arm.get('alpha'))==.65
                assert arm['sha256']==data['sha256']
        for key,v in meta['arms'].items():
            name=tag+'/'+key if key!='prior' else 'prior'
            digest=v['sha256']
            path=directory/key/STOCK
            assert refs[key]['sha256']==digest and v['detections']==70500
            assert masks(path,digest)==original
            if name in cases:
                assert name=='prior' and cases[name]['sha256']==digest
            cases[name]=v
            scores[name]=refs[key]
            tasks.setdefault(digest,(name,path,digest))
    with ProcessPoolExecutor(a.workers,initializer=pair.initialize,initargs=(a.root,)) as pool:
        values=dict(pool.map(pair.evaluate,tasks.values()))
    draws={v[2] for v in values.values()}
    assert len(draws)==1
    rows=[]
    for name,v in cases.items():
        info,dist,_=values[v['sha256']]
        assert all(info[k]==scores[name][k] for k in ('sha256','metrics','detections'))
        v.update(info)
        v['comparisons']={}
        controls=['prior','multi_score/unique40','multi_dense/unique50','multi_sar/unique50']
        if name!='prior':
            controls.append('multi_dense/'+name.split('/')[1])
        for ref in dict.fromkeys(controls):
            if ref in cases and name!=ref:
                v['comparisons'][ref]=pair.intervals(dist-values[cases[ref]['sha256']][1])
        ap=v['comparisons'].get('prior',{}).get('AP',dict(delta=0.,lo=0.,hi=0.))
        rows.append(dict(name=name,**info['metrics'],**ap,moved=v['moved'],sha256=v['sha256']))
    report=dict(split='DEV705',images=705,annotations=1782,original=HISTORICAL,groups=pair.GROUPS,
                draws=pair.DRAWS,seed=pair.RNG_SEED,weights_sha256=draws.pop(),unchanged_mask_multisets=True,
                units='AP points',method='One composite per arm. Paired 95% prefix bootstrap conditional on '
                'these predictions. No correction for DEV selection. CSV compares to prior.',
                sources=sources,cases=cases)
    with a.out.with_suffix('.json').open('x',encoding='utf8') as fp:
        json.dump(report,fp,allow_nan=False,indent=2)
        fp.write('\n')
    with a.out.with_suffix('.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:-r['AP']))
    print('verified',len(rows),max(r['AP'] for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','prior','work','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--groups',nargs='+',default=['multi_score','multi_dense','multi_sar'])
    run(p.parse_args())
