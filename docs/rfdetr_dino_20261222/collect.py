"""Build a private input manifest, rescore DEV, check FIT updates and frozen reserve."""
import json
import sys
import argparse
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paired_runs as pair
from score import m
from collections import defaultdict


def read(p):
    return json.loads(p.read_bytes())


def run(a):
    files=defaultdict(dict)
    trace=defaultdict(dict)
    reserve=defaultdict(dict)
    gt,groups=m.ground_truth(a.root,'rsdd')
    assert len(gt['images'])==74 and len(gt['annotations'])==81 and len(set(groups.values()))==13
    sizes={r['id']:[512,512] for r in gt['images']}
    for seed in ['5202','5203']:
        for tag in ['base','anchor',*a.cases]:
            old=tag in ('base','anchor')
            folder=a.work/seed/tag
            if old:
                group,arm=('fine','base') if tag=='base' else ('cross','direct_plain65')
                folder=a.prior/seed/group
            elif not (folder/'scores.json').is_file():
                continue
            def path(split):
                return (folder/split/arm if old else folder/split)/m.STOCK
            def meta(split):
                info=read(folder/split/'export.json')
                return info['arms'][arm] if old else info
            if not old:
                stats=read(folder/'train.json')
                assert stats['name']==tag and str(stats['seed'])==seed
                assert stats['sha256']==sha256((folder/'updates.pt').read_bytes()).hexdigest()
                if stats['sites']:
                    assert max(stats['initial'].values())==0.
                for name,item in stats['groups'].items():
                    assert min(item[k] for k in ('grad1','grad2','first_update'))>0
                    active=item.pop('active')
                    item['active_tensors_step2']=len(active)
                    assert len(active)
                    if name=='dino':
                        layers=sorted({1+int(k.split('.encoder.layer.')[1].split('.')[0])
                                       for k in active if '.encoder.layer.' in k})
                        assert layers==list(range(13-stats['depth'],13)),layers
                        item['active_blocks']=layers
                    if name=='branch':
                        assert all(any(k.startswith('branches.'+s.split('-')[0]+'.') and '.write.' not in k
                                       for k in active) for s in stats['sites'])
                trace[tag][seed]=stats
            files[tag][seed]=str(path('dev').resolve())
            rows,h=m.predictions(path('rsdd'),sizes)
            assert meta('rsdd')['sha256']==h and meta('rsdd')['detections']==len(rows)
            metrics,_=m.coco_score(gt,rows)
            reserve[tag][seed]=dict(metrics=metrics,detections=len(rows),sha256=h)
    assert all(c in files for c in a.cases)
    contrasts=[['anchor','base']]
    for tag in a.cases:
        for ref in ['full','head','plain6','sar6']:
            if ref in files and ref!=tag:
                contrasts.append([tag,ref])
    for t in a.compare:
        if t not in contrasts:
            contrasts.append(t)
    manifest=a.work/('input_'+a.out.name+'.json')
    manifest.write_text(json.dumps(dict(cases=files,ref='anchor',comparisons=contrasts)),encoding='utf8')
    pair.run(argparse.Namespace(root=a.root,manifest=manifest,out=a.out,workers=a.workers))
    results=read(a.out/'summary.json')
    for tag,slots in files.items():
        for s in slots:
            if tag in ('base','anchor'):
                group,arm=('fine','base') if tag=='base' else ('cross','direct_plain65')
                previous=read(a.prior/s/group/'scores.json')[arm]
            else:
                previous=read(a.work/s/tag/'scores.json')['dev']
            new=results['cases'][tag]['seeds'][s]
            assert all(new[k]==previous[k] for k in ['sha256','detections','metrics'])
    for filename,obj in [('trained.json',trace),('reserve.json',dict(dataset='Instance-RSDD, author training subset',
            images=74,annotations=81,groups=13,results=reserve))]:
        with (a.out/filename).open('x') as f:
            json.dump(obj,f,allow_nan=False,indent=2)
            f.write('\n')
    print('Validated',len(trace),'configurations',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','prior','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--compare',action='append',nargs=2,default=[])
    p.add_argument('--workers',type=int,default=4)
    run(p.parse_args())
