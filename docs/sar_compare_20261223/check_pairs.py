"""Reproduce fixed-threshold counts with pycocotools across all images, including the empty scene."""
import argparse
from pathlib import Path
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from cases import digest,ev,group,inputs,mu,read,rle

def main(a):
    data=read(a.report)
    assert data['script']==digest(Path(__file__).parent/'pairs.py')
    db,ids=ev.ground_truth(a.root/'annotations/test2017.json','test')
    groups=group(db['annotations'])
    near={}
    for i,objects in groups.items():
        rects=[mu.toBbox(rle(t)) for t in objects]
        for j,(x,y,w,h) in enumerate(rects):
            for l,(u,v,m,n) in enumerate(rects[:j]):
                if max(x-u-m,u-x-w,0)**2+max(y-v-n,v-y-h,0)**2<=64:
                    near.setdefault(i,[]).append((j,l))
    assert len(near)==data['images_with_pairs'] and sum(map(len,near.values()))==data['pairs']
    for tag,(_,file,pin,_) in inputs(a).items():
        rec=data['systems'][tag]
        assert pin==rec['prediction']==digest(file)
        with redirect_stdout(StringIO()):
            gt=ev.COCO()
            gt.dataset=deepcopy(db)
            gt.createIndex()
            dt=gt.loadRes(str(file))
            test=ev.COCOeval(gt,dt,'segm')
            test.params.imgIds=sorted(ids)
            test.params.catIds=[1]
            test.params.maxDets=[100]
            test.params.iouThrs=np.array([.50,.75])
            test.params.areaRng=test.params.areaRng[:1]
            test.params.areaRngLbl=['all']
            test.evaluate()
        assert len(test.evalImgs)==data['images']
        for row in rec['rows']:
            total,n,p=0,np.zeros(2,int),np.zeros(2,int)
            for entry in test.evalImgs:
                if entry is None:continue
                i=entry['image_id']
                assert entry['gtIds']==[t['id'] for t in groups[i]]
                rank=np.asarray(entry['dtScores'])>=row['score']
                total+=int(rank.sum())
                # gtMatches holds positive detection IDs, even when an annotation ID equals zero.
                matched=np.isin(entry['gtMatches'],np.asarray(entry['dtIds'])[rank])
                n+=matched.sum(axis=1).astype(int)
                for l,r in near.get(i,[]):
                    p+=matched[:,l]&matched[:,r]
            assert (total,*n,*p)==tuple(row[k] for k in ('detections','hits50','hits75','pairs50','pairs75')),(tag,row,total,n,p)
        print(tag,'OK',flush=True)
    print('VERIFIED',len(data['systems']),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','bank','pred-root','report'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--cats',nargs='+',default=['cat_base','cat'])
    main(cli.parse_args())
