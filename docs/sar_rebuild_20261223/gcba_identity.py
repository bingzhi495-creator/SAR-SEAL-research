"""Corroborate the positional GCBANet export without fitting any permutation.
Test the published box AP table and a deliberately misaligned negative control.
Original annotation IDs are retained throughout. No predictions are edited.
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from collections import defaultdict
import json,sys
import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gcba_archive import parse,GT,GCBAPKL,digest,read,PAPER

BBOX=dict(AP=69.4,AP50=89.8,AP75=79.2,APs=70.4,APm=71.3,APl=32.2)
def main(a):
    assert __debug__ and digest(a.gt)==GT and digest(a.pkl)==GCBAPKL
    assert digest(a.pred)==read(HERE/'results/gcba.json')['systems']['gcba']['pred_sha256']
    src=parse(a.pkl.read_bytes())
    ids=[im['id'] for im in read(a.gt)['images']]
    assert ids==list(range(1962)) and len(src)==len(ids)
    with redirect_stdout(StringIO()):gt=COCO(str(a.gt))
    pred=defaultdict(list)
    for r in read(a.pred):pred[r['image_id']].append(r)
    det=[]
    refs={}
    for i,([boxes],[masks]) in zip(ids,src):
        assert len(pred[i])==len(boxes)==len(masks)
        refs[i]=[gt.annToRLE(an) for an in gt.imgToAnns[i]]
        for b,m,p in zip(boxes,masks,pred[i]):
            assert p['score']==float(b[4]) and p['segmentation']['counts']==m['counts'].decode('ascii')
            det.append(dict(image_id=i,category_id=1,bbox=[float(q) for q in (b[0],b[1],b[2]-b[0],b[3]-b[1])],score=p['score']))
    with redirect_stdout(StringIO()):
        dt=gt.loadRes(det)
        ev=COCOeval(gt,dt,'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    metrics={k:float(v)*100 for k,v in zip(BBOX,ev.stats)}
    def probe(offset):
        pairs=0
        for i in ids:
            pm=[p['segmentation'] for p in pred[i]]
            gm=refs[(i+offset)%len(ids)]
            if gm and pm and np.max(mu.iou(pm,gm,[0]*len(gm)))>=.50:pairs+=1
        return pairs
    out=dict(metric='bbox AP in points. Probe counts images with at least one mask IoU >= .50 against a GT; all archived detections.',
             table=PAPER,archive_sha256=GCBAPKL,source=digest(Path(__file__)),gt_sha256=GT,images=len(ids),
             reported_bbox=BBOX,recomputed_bbox=metrics,official_order=probe(0),cyclic_plus_one=probe(1),
             caveat='The diagnostic does not certify a file-level ID for every image or establish model identity.')
    print(out)
    with a.output.open('x',encoding='utf8') as f:json.dump(out,f,indent=2,allow_nan=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['gt','pkl','pred','output']:p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
