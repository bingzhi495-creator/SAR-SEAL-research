"""Fixed-score instance diagnostics. Inputs are the same frozen predictions as cases.py."""
import argparse
import collections
import json
import numpy as np
from pathlib import Path
from cases import digest,ev,inputs,group,read,rle,mu

THRESHOLDS=[.1,.2,.3,.4,.5,.6]

def pair_index(box):
    # Continuous distance between axis-aligned extents of rasterized GT masks.
    p=box[:,:2]
    e=p+box[:,2:]
    gap=p[:,None]-e[None,:]
    dist=np.linalg.norm(np.maximum(0,np.maximum(gap,gap.transpose(1,0,2))),axis=-1)
    return np.stack(np.where(np.triu(dist<=8,1)),axis=1)

def hit(matrix,cut):
    # One-to-one, descending detection score. Last GT wins exact ties as in COCO.
    ans=np.zeros(matrix.shape[1],bool)
    for row in matrix:
        ids=np.flatnonzero((row>=cut)&~ans)
        if ids.size:
            j=ids[::-1]
            ans[j[np.argmax(row[j])]]=True
    return ans

def main(a):
    assert __debug__ and not a.out.exists()
    db,groups=ev.ground_truth(a.root/'annotations/test2017.json','test')
    assert len(groups)==1962 and len(db['annotations'])==5922
    assert not any(t.get('iscrowd') or t.get('ignore') for t in db['annotations'])
    gt={k:([],np.empty((0,2),dtype=np.int64)) for k in groups}
    for k,v in group(db['annotations']).items():
        masks=[rle(t) for t in v]
        gt[k]=masks,pair_index(mu.toBbox(masks))
    total=sum(len(v[0]) for v in gt.values())
    edges=sum(len(v[1]) for v in gt.values())
    dense=sum(len(v[1])>0 for v in gt.values())
    assert total==5922 and len(gt)==len(groups) and sum(not g for g,p in gt.values())==1
    print(total,edges,dense,flush=True)
    out=dict(images=len(groups),annotations=total,pairs=edges,images_with_pairs=dense,
             gt_sha256=ev.JPG_TEST,script=digest(Path(__file__)),cases=digest(Path(__file__).parent/'cases.py'),
             definition='Each unordered pair of raster mask bounding rectangles with gap <=8 px. Stable top 100, score >= cut. Empty masks retained. Distinct greedy matches at IoU >=0.50 or >=0.75. No excluded GT.',
             systems={})
    for tag,(name,file,sha,_) in inputs(a).items():
        assert digest(file)==sha
        preds=group(read(file))
        assert set(preds)<=set(gt)
        counters=[collections.Counter() for _ in THRESHOLDS]
        for k,(g,pairs) in gt.items():
            rows=sorted(preds[k],key=lambda r:-r['score'])[:100]
            rows=[r for r in rows if r['score']>=.10]
            assert all(r['category_id']==1 for r in rows)
            masks=[r['segmentation'] for r in rows]
            mat=mu.iou(masks,g,[0]*len(g)) if rows and g else np.empty((len(rows),len(g)))
            assert np.isfinite(mat).all()
            for t,c in zip(THRESHOLDS,counters):
                n=sum(r['score']>=t for r in rows)
                c['detections']+=n
                for iou,s in [(.5,'50'),(.75,'75')]:
                    matched=hit(mat[:n],iou)
                    c['hits'+s]+=int(matched.sum())
                    c['pairs'+s]+=int(matched[pairs].all(axis=1).sum())
        for t,c in zip(THRESHOLDS,counters):
            c['score']=t
            assert c['hits50']<=min(total,c['detections']) and c['pairs50']<=edges
        assert digest(file)==sha
        out['systems'][tag]=dict(name=name,prediction=sha,rows=[dict(c) for c in counters])
        print(tag,dict(counters[2]),flush=True)
    with a.out.open('x',encoding='utf8') as f:
        json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False)
    print('VERIFIED',len(out['systems']))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','bank','pred-root','out'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--cats',nargs='+',default=['cat_base','cat'])
    main(cli.parse_args())
