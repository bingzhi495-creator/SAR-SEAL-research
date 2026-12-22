"""Validation only. Diagnose best available mask overlap without changing ranking or outputs."""
import sys,json,argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from pycocotools import mask
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
import evaluate as ev

def read(p):return json.loads(p.read_bytes())

def overlap(candidates,gt):
    if not candidates:return np.zeros(len(gt))
    return mask.iou(candidates,gt,[0]*len(gt)).max(axis=0)

def summarize(a):
    # Threshold interval is half-open on the right. One candidate may explain more than one GT.
    x=np.array(a)
    area,boxes,coarse,single,full=x.T
    def distribution(z):
        return {str(t):int((z>=t).sum())for t in (.50,.75,.85,.90,.95)}
    misses={}
    for t in (.75,.9):
        bad=full<t
        misses[str(t)]=dict(total=int(bad.sum()),box_below_50=int((bad&(boxes<.50)).sum()),
                            box_50_to_75=int((bad&(boxes>=.50)&(boxes<.75)).sum()),
                            box_at_least_75=int((bad&(boxes>=.75)).sum()))
    def transitions(left,right):
        return {str(t):dict(gained=int(((left<t)&(right>=t)).sum()),
                            lost=int(((left>=t)&(right<t)).sum())) for t in (.50,.75,.90)}
    return dict(instances=len(x),proposals=distribution(boxes),coarse_one=distribution(coarse),
                main_one=distribution(single),primary=distribution(full),primary_misses=misses,
                refined_vs_coarse_one=transitions(coarse,single),
                primary_vs_main_one=transitions(single,full))
def analyze(a,system,gt,groups):
    folder={'own':'scale_detail','extended':'hybrid_detail'}[system]
    val='val_scale' if system=='own' else 'val_hybrid'
    pred=a.work/folder
    src=a.work/val/'boxes.json'
    receipt=read(pred/'receipt.json')
    assert receipt['proposal']==ev.digest(src)
    proposals=read(src)
    assert proposals['meta']['split']=='val' and not proposals['meta']['oracle']
    pick='main_quality' if system=='own' else 'main_certainty'
    metrics=read(HERE/'results'/(folder+'.json'))['results']
    pins={}
    fields=[]
    for k in ('coarse_one','main_one',pick):
        name=pred/(k+'.jsonl')
        pin=metrics[k]['sha256']
        assert pin==receipt['results'][k]['sha256']
        rows,_,_=ev.read_detections(name,groups,pin)
        pins[k]=pin
        table=defaultdict(list)
        for t in rows:table[t['image_id']].append(t['segmentation'])
        fields.append(table)
    labels=defaultdict(list)
    for r in gt['annotations']:labels[r['image_id']].append(r)
    data=[]
    for img,rows in labels.items():
        g=[mask.merge(mask.frPyObjects(r['segmentation'],800,800))for r in rows]
        # Report the actual COCO pixel count in this diagnostic only.
        sizes=mask.area(g)
        ground=[r['bbox']for r in rows]
        boxes=[[x,y,X-x,Y-y]for x,y,X,Y,_ in proposals['data'][str(img)]]
        bov=overlap(boxes,ground)
        mov=[overlap(f[img],g)for f in fields]
        data.extend(zip(sizes,bov,*mov))
    x=np.asarray(data)
    assert len(x)==1912 and (x[:,0]==0).sum()==1
    x=x[x[:,0]>0]
    bands={'all_nonempty':x,'pixels_1_99':x[x[:,0]<100],
           'pixels_100_399':x[(x[:,0]>=100)&(x[:,0]<400)],'pixels_400_up':x[x[:,0]>=400]}
    return dict(primary=pick,proposal_sha256=receipt['proposal'],prediction_sha256=pins,
                by_raster_area={k:summarize(v)for k,v in bands.items()})
def run(a):
    gt,g=ev.ground_truth(a.root/'annotations/train2017.json','val')
    report=dict(split='val',images=len(g),gt_instances=1912,empty_excluded=1,
        definition='Counts by GT, threshold inclusive. Best overlap among retained outputs, ignoring order and one-to-one matching. Proposal overlap uses original annotation boxes. Mask overlap uses original COCO raster. Neither AP nor COCO recall.',
        systems={s:analyze(a,s,gt,g) for s in ('own','extended')})
    with a.out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
    for system,r in report['systems'].items():print(system,r['by_raster_area']['all_nonempty'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
