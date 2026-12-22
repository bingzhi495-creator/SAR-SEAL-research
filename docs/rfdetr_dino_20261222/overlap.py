"""Mask overlap analysis on jointly detected ships, with separate accounting of misses."""
from pathlib import Path
import argparse
import sys
import json
import numpy as np
from pycocotools import mask as api
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_runs import score,require
from pycocotools.coco import COCO


def setup(root):
    global gt,truth,sizes
    gt,_=score.m.ground_truth(root,'dev')
    db=COCO()
    db.dataset=gt
    with redirect_stdout(StringIO()):
        db.createIndex()
    truth={a['id']:db.annToRLE(a) for a in gt['annotations']}
    sizes={i['id']:[800,800] for i in gt['images']}


def evaluate(job):
    name,source,digest=job
    rows,h=score.m.predictions(Path(source),sizes)
    require(h==digest,'Changed source')
    _,matches=score.m.coco_score(gt,rows)
    table={}
    for k,aid in matches.items():
        v=float(api.iou([rows[k]['segmentation']],[truth[aid]],[0])[0,0])
        require(v>=.5-1e-9 and aid not in table,'Unexpected COCO match')
        table[aid]=v
    return name,table


def measures(a,b,group):
    front=group.intersection(a)
    ref=group.intersection(b)
    shared=sorted(front.intersection(ref))
    diff=np.array([a[k]-b[k] for k in shared])
    return dict(gt=len(group),candidate_hits50=len(front),control_hits50=len(ref),
                recovered=len(front-ref),lost=len(ref-front),common=len(shared),
                common_mean_iou_delta_points=float(100*diff.mean()) if shared else None,
                increased=int((diff>0).sum()),decreased=int((diff<0).sum()),
                candidate_above75=sum(a[k]>=.75 for k in front),
                control_above75=sum(b[k]>=.75 for k in ref))


def run(a):
    setup(a.root)
    bins={k:set() for k in ('all','small','larger','elongated','short_axis_le_12','close')}
    anns=gt['annotations']
    for d in anns:
        k=d['id']
        bins['all'].add(k)
        bins['small' if d['area']<1024 else 'larger'].add(k)
        w,h=d['bbox'][2:]
        if max(w,h)>=3*min(w,h):
            bins['elongated'].add(k)
        if min(w,h)<=12:
            bins['short_axis_le_12'].add(k)
        cx,cy=d['bbox'][0]+w/2,d['bbox'][1]+h/2
        for f in anns:
            if f['image_id']!=d['image_id'] or k==f['id']:
                continue
            x,y,u,v=f['bbox']
            if (cx-x-u/2)**2+(cy-y-v/2)**2<=48**2:
                bins['close'].add(k)
                break
    spec=json.loads(a.manifest.read_bytes())
    summary=json.loads((a.results/'summary.json').read_bytes())
    tasks=[((tag,s),path,summary['cases'][tag]['seeds'][s]['sha256'])
           for tag,sub in spec['cases'].items() for s,path in sub.items()]
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(a.root,)) as pool:
        tables=dict(pool.map(evaluate,tasks))
    pairs={}
    for (tag,s),table in tables.items():
        for ref in ['anchor','full','plain6']:
            if ref==tag or (ref,s) not in tables:
                continue
            pairs.setdefault(tag+' vs '+ref,{})[s]={k:measures(table,tables[ref,s],v) for k,v in bins.items()}
    report=dict(split='DEV705',rule='GT instances matched by COCO at 0.50. IoU delta uses common GT identities only. '
           'Above75 counts use these fixed assignments, not a new COCO pass. Groups overlap.',
           bins=dict(small='area < 1024',larger='area >= 1024',elongated='axis-aligned bbox ratio >= 3',
           short_axis_le_12='short side of axis-aligned bbox <= 12',close='another bbox center within 48 pixels'),
           counts={k:len(v) for k,v in bins.items()},pairs=pairs)
    with (a.results/'overlap.json').open('x') as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
        fp.write('\n')
    print(report['counts'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','manifest','results']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    run(p.parse_args())
