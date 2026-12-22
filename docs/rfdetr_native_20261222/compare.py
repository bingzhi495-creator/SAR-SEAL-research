"""Re-evaluate DEV outputs using identical groups. Fusion arms never count as separate seeds."""
import sys
from pathlib import Path
import argparse
import json
import csv
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rfdetr_dino_20261222'))
import paired_runs as pair
from score import m


def read(p):
    return json.loads(p.read_bytes())


def save(p,data):
    with p.open('x',encoding='utf8') as fp:
        json.dump(data,fp,indent=2,allow_nan=False)
        fp.write('\n')


def single(a):
    gt,groups=m.ground_truth(a.root,'rsdd')
    sizes={i['id']:[512,512] for i in gt['images']}
    assert len(sizes)==74 and len(gt['annotations'])==81 and len(set(groups.values()))==13
    refs={}
    cases={}
    reserve={}
    exports={}
    for seed in ('5202','5203'):
        for stage in a.groups:
            src=a.dest/seed/stage/'id'
            records=read(src/'scores.json')
            out=read(src/'dev/export.json')
            assert out['seed']==int(seed) and out['images']==705
            ext=read(src/'rsdd/export.json')
            assert ext['seed']==int(seed) and ext['images']==74
            exports.setdefault(stage,{})[seed]=dict(dev=out,rsdd=ext)
            for tag,item in records.items():
                key=tag if tag=='stock' or stage==a.groups[0] else stage+'_'+tag
                assert item['sha256']==out['arms'][tag]['sha256']
                if key=='stock':
                    old=read(a.previous/seed/'cf/scores.json')['boost_lower']
                    assert old==item
                elif key in cases and seed in cases[key]:
                    raise ValueError('Duplicate arm')
                cases.setdefault(key,{})[seed]=str((src/'dev'/tag/m.STOCK).resolve())
                refs.setdefault(key,{})[seed]=item
                detections,h=m.predictions(src/'rsdd'/tag,sizes)
                r=ext['arms'][tag]
                assert r['sha256']==h and r['detections']==len(detections)
                metrics,_=m.coco_score(gt,detections)
                reserve.setdefault(key,{})[seed]=dict(metrics=metrics,detections=len(detections),sha256=h)
    assert all(set(c)=={'5202','5203'} for c in cases.values())
    contrasts=[pair_ for pair_ in a.compare]
    manifest=a.dest/('input_'+a.out.name+'.json')
    save(manifest,dict(cases=cases,ref='stock',comparisons=contrasts))
    pair.run(argparse.Namespace(root=a.root,manifest=manifest,out=a.out,workers=a.workers))
    checked=read(a.out/'summary.json')
    for key,by_seed in refs.items():
        for s,item in by_seed.items():
            assert all(item[k]==checked['cases'][key]['seeds'][s][k] for k in ('sha256','metrics','detections'))
    save(a.out/'reserve.json',dict(images=74,annotations=81,groups=13,results=reserve))
    save(a.out/'edits.json',exports)
    print('verified',len(refs))


def composite(a):
    tasks={}
    ref={}
    sources={}
    for stage in a.groups:
        path=a.dest/stage
        info=read(path/'export.json')
        refs=read(path/'scores.json')
        sources[stage]=info
        for tag,v in refs.items():
            key=stage+'_'+tag
            assert v['sha256']==info['arms'][tag]['sha256']
            ref[key]=v
            tasks.setdefault(v['sha256'],(key,path/tag/m.STOCK,v['sha256']))
    with ProcessPoolExecutor(a.workers,initializer=pair.initialize,initargs=(a.root,)) as pool:
        scores=dict(pool.map(pair.evaluate,tasks.values()))
    weights={d[2] for d in scores.values()}
    assert len(weights)==1
    results={}
    rows=[]
    for k,v in ref.items():
        info,obs,_=scores[v['sha256']]
        assert all(info[i]==v[i] for i in ('metrics','sha256','detections'))
        comparisons={name:pair.intervals(obs-scores[ref[name]['sha256']][1]) for name in a.ref}
        results[k]=dict(**info,comparisons=comparisons)
        rows.append(dict(name=k,**info['metrics'],vs=a.ref[0],**comparisons[a.ref[0]]['AP']))
    a.out.mkdir(parents=True)
    save(a.out/'summary.json',dict(split='DEV705',images=705,annotations=1782,groups=28,draws=1000,
        seed=pair.RNG_SEED,weights=weights.pop(),sources=sources,results=results))
    with (a.out/'summary.csv').open('x',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows,key=lambda row:-row['AP']))
    print('verified',len(rows),max(r['AP'] for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','dest','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--previous',type=Path)
    p.add_argument('--groups',nargs='+',required=True)
    p.add_argument('--ref',nargs='+')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--compare',nargs=2,action='append',default=[])
    a=p.parse_args()
    (composite if a.ref else single)(a)
