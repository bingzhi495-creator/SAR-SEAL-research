"""Post hoc inshore omission audit for closed prediction files.
No re-ranking or system changes. Attribution is by available final masks only.
"""
import argparse,json,sys
from collections import defaultdict,Counter
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from shore_score import sha,groups,read,check_rle,area,overlap

CODES=['tp','recover_at_010','recover_below_010','one_to_one','partial','disjoint','empty_gt']
NOTES=[
    'TP with score >= 0.30',
    'FN at 0.30 but matched if lowered to 0.10',
    'FN at both thresholds but matched later without a score cut',
    'IoU >= 0.50 exists, never matched in the complete greedy pass',
    'Best available mask has 0 < IoU < 0.50',
    'No mask intersects the nonempty GT',
    'GT has zero rasterized area'
]

def merge(masks):return mu.merge(masks) if masks else None

def partition(gt,pred):
    n=len(gt)
    g=[t[1] for t in gt]
    d=[t['segmentation'] for t in pred]
    q=mu.iou(d,g,[0]*n) if d and g else np.zeros((len(d),n))
    assert np.isfinite(q).all()
    assignment=np.full(n,-1,int)
    for i,row in enumerate(q):
        choices=np.flatnonzero((row>=.5)&(assignment<0))[::-1]
        if choices.size:
            assignment[choices[np.argmax(row[choices])]]=i
    types=[]
    for j,i in enumerate(assignment):
        if i!=-1:
            score=pred[i]['score']
            label=0 if score>=.30 else 1 if score>=.10 else 2
        else:
            best=float(q[:,j].max()) if d else 0
            label=6 if area(g[j])==0 else 3 if best>=.50 else 4 if best>0 else 5
        types.append(CODES[label])
    return types

def audit(gts,rows,stored):
    counts=Counter()
    per_size=defaultdict(Counter)
    per_image=Counter()
    areas=Counter()
    masks=Counter()
    mixed=0
    for img,truth in gts.items():
        preds=sorted(rows[img],key=lambda r:-r['score'])[:100]
        bins=defaultdict(list)
        labels=partition(truth,preds)
        counts.update(labels)
        for (annot,m),k in zip(truth,labels):
            a=annot['area']
            per_size['s' if a<1024 else 'm' if a<9216 else 'l'][k]+=1
            bins[k].append(m)
        per_image.update(bins.keys())
        p=merge([row['segmentation'] for row in preds if row['score']>=.30])
        g=merge([r[1] for r in truth])
        miss=area(g)-overlap(g,p)
        masks.update(gt=area(g),pred=area(p),omitted=miss)
        # Exclude overlap between distinct diagnostic classes from each class.
        # Report that overlap explicitly instead of attributing it twice.
        chunks={k:merge(v) for k,v in bins.items()}
        assigned=0
        for k,region in chunks.items():
            exclude=merge(([p] if p else [])+[m for j,m in chunks.items() if j!=k])
            unique=area(region)-overlap(region,exclude)
            assert unique>=0
            areas[k]+=unique
            assigned+=unique
        assert assigned<=miss
        mixed+=miss-assigned
    assert stored['threshold']==.3
    assert counts['tp']==stored['TP'] and sum(counts.values())-counts['tp']==stored['FN']
    assert [masks['gt'],masks['pred'],masks['gt']-masks['omitted']]==stored['union_pixels']
    assert sum(areas.values())+mixed==masks['omitted']
    return dict(instances=dict(counts),by_annotation_area={k:dict(v) for k,v in per_size.items()},
                images_with_class=dict(per_image),omitted_pixels_exclusive=dict(areas),
                mixed_omitted_pixels=mixed,pixels=dict(masks))

def main(a):
    assert __debug__ and not a.output.exists()
    selected,metadata=groups(a.root,a.metadata)
    idx=set(selected['inshore'])
    with redirect_stdout(StringIO()):gt=COCO(str(a.root/'annotations/test2017.json'))
    gtmask={i:[(t,gt.annToRLE(t)) for t in gt.imgToAnns[i]] for i in sorted(idx)}
    result=dict(source_sha256=sha(Path(__file__)),scope='inshore, stable top 100 per image, mask IoU >= .50. Exclusive GT area classes s <1024, m <9216, l otherwise. Mixed omissions counted once.',
                images=len(idx),classes=dict(zip(CODES,NOTES)),systems={})
    for tag,filename in a.model:
        report=read(a.report)
        assert metadata==report['source']
        ref=report['systems'][tag]
        path=Path(filename)
        assert tag not in result['systems'] and sha(path)==ref['pred_sha256']
        rows=defaultdict(list)
        for row in read(path):
            if row['image_id'] not in idx:continue
            check_rle(row['segmentation']['counts'])
            rows[row['image_id']].append(row)
        data=audit(gtmask,rows,ref['inshore'])
        assert sha(path)==ref['pred_sha256']
        result['systems'][tag]=dict(data,pred_sha256=ref['pred_sha256'])
        print(tag,data['instances'],data['omitted_pixels_exclusive'],flush=True)
    with a.output.open('x',encoding='utf8') as f:json.dump(result,f,allow_nan=False,indent=2)
    print('VERIFIED',sha(a.output),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','metadata','report','output'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--model',nargs=2,required=True,action='append',metavar=('KEY','FILE'))
    main(cli.parse_args())
