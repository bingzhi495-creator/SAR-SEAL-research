"""Validation-only geometric diagnostics. Max-IoU coverage is not AP."""
from pathlib import Path
from collections import defaultdict
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as e
import numpy as np
from pycocotools import mask

def read(f):return json.loads(f.read_bytes())

def stat(v):
    return dict(instances=len(v),mean_best_iou=float(v.mean()),
                covered={str(t):int(np.sum(v>=t)) for t in (.50,.75,.85,.90,.95)})

def run(a):
    db,groups=e.ground_truth(a.gt,'val')
    report=read(a.report)
    assert report['split']=='val' and report['gt_sha256']==e.digest(a.gt)
    byimage=defaultdict(list)
    areas=[]
    for row in db['annotations']:
        rle=mask.merge(mask.frPyObjects(row['segmentation'],800,800))
        byimage[row['image_id']].append((len(areas),rle))
        areas.append(int(mask.area(rle)))
    areas=np.asarray(areas)
    assert len(areas)==1912
    strata={'all':areas>=0,'lt256':areas<256,'256to1023':(areas>=256)&(areas<1024),'ge1024':areas>=1024}
    best={}
    results={}
    for key in ('unaligned','trio','one','weak_one','ref','weak_ref','weak_q','no_native','no_inverse','score_only'):
        dt,_,_=e.read_detections(a.directory/(key+'.jsonl'),groups,report['results'][key]['sha256'])
        byid=defaultdict(list)
        for d in dt:byid[d['image_id']].append(d['segmentation'])
        v=np.zeros(len(areas))
        for i,rows in byimage.items():
            if not byid[i]:continue
            ids,truth=zip(*rows)
            v[list(ids)]=mask.iou(byid[i],list(truth),[0]*len(truth)).max(0)
        best[key]=v
        results[key]={k:stat(v[keep]) for k,keep in strata.items()}
    paired={}
    for u,v in [('weak_q','no_native'),('weak_q','ref'),('weak_one','one'),('weak_q','weak_one')]:
        stats={}
        for k,keep in strata.items():
            x,y=best[u][keep],best[v][keep]
            stats[k]=dict(improved=int((x>y).sum()),degraded=int((x<y).sum()),unchanged=int((x==y).sum()),
                mean_difference=float((x-y).mean()),gain90=int(((x>=.9)&(y<.9)).sum()),
                loss90=int(((x<.9)&(y>=.9)).sum()))
        paired[u+' vs '+v]=stats
    out=dict(split='val',images=552,instances=1912,source_sha256=e.digest(a.report),
             method='per GT best IoU among top 100 of each image, no assignment, no penalty for FP',
             size='COCO rasterized mask pixel count',results=results,changes=paired)
    with a.out.open('x',encoding='utf8') as f:json.dump(out,f,allow_nan=False,indent=2)
    print(len(results),len(paired),results['weak_q']['all'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('gt','directory','report','out'):p.add_argument('--'+k,required=True,type=Path)
    run(p.parse_args())
