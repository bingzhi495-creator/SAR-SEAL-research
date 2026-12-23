"""Score closed MMDetection COCO exports. Never change IDs or select checkpoints by score."""
from pathlib import Path
import json,sys,argparse
from contextlib import redirect_stdout
from io import StringIO
from copy import deepcopy
import numpy as np
from pycocotools import mask as mu
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC.parent/'rfdetr_prompt_20261222'))
import evaluate as ev

def read(p):return json.loads(p.read_bytes(),object_pairs_hook=ev.unique)

def verify(path,db,groups,pin):
    assert ev.digest(path)==pin
    rows=read(path)
    counts={k:0 for k in groups}
    scores=dict.fromkeys(groups,1.)
    for d in rows:
        j=d['image_id']
        assert d['category_id']==1 and d['segmentation']['size']==[800,800] and 0<=d['score']<=scores[j]
        scores[j]=d['score']
        counts[j]+=1
    assert max(counts.values())<=100
    empty=int((mu.area([d['segmentation']for d in rows])==0).sum())
    with redirect_stdout(StringIO()):
        gt=ev.COCO()
        gt.dataset=deepcopy(db)
        gt.createIndex()
        pr=gt.loadRes(str(path))
        assert len(pr.anns)==len(rows)
        state=ev.COCOeval(gt,pr,'segm')
        state.params.catIds=[1]
        state.params.imgIds=sorted(groups)
        state.params.maxDets=[1,10,100]
        state.evaluate()
        state.accumulate()
        state.summarize()
    m={k:float(t*100) for k,t in zip(['AP','AP50','AP75','APs','APm','APl'],state.stats)}
    aps=state.eval['precision'][:,:,0,0,-1].mean(1)*100
    assert abs(aps.mean()-m['AP'])<1e-9
    m.update(AP90=float(aps[8]),AP95=float(aps[9]),AR100=float(100*state.stats[8]))
    assert ev.digest(path)==pin
    return dict(metrics=m,empty_masks=empty,empty_images=sum(x==0 for x in counts.values()),
                detections=len(rows),coco_sha256=pin)

def main(a):
    assert __debug__
    jobs={}
    for tag in a.tags:
        assert tag.isidentifier()
        rec=read(a.bank/(tag+'.receipt.json'))
        assert rec['model']==tag and rec['roster']==ev.SPLITS['test'][3] and rec['split']=='test'
        assert rec['images']==1962 and rec['source_sha256']==ev.digest(SRC/'replay.py')
        p=a.bank/(tag+'.json')
        assert ev.digest(p)==rec['pred_sha256']
        jobs[tag]=(p,rec)
    db,g=ev.ground_truth(a.root/'annotations/test2017.json','test')
    out=dict(images=len(g),annotations=len(db['annotations']),groups=len(set(g.values())),
           split='test',metric='COCO segm',units='percent',max_dets=[1,10,100],source_sha256=ev.digest(Path(__file__)),
           gt_sha256=ev.JPG_TEST,roster=ev.SPLITS['test'][3],results={},
           scope='Local archived checkpoints, original test resize, ship label 0. Training roster not independently certified. Speed here used first 72 validation images, 8 warm-up.')
    for tag,(p,rec) in jobs.items():
        r=verify(p,db,g,rec['pred_sha256'])
        assert r['detections']==rec['detections']
        out['results'][tag]=dict(r,run=rec)
        print(tag,r['metrics'],flush=True)
    with a.out.open('x',encoding='utf8',newline='\n') as f:json.dump(out,f,allow_nan=False,indent=2)
    print('VERIFIED',ev.digest(a.out),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','bank','out'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--tags',nargs='+',default=['maskrcnn','point_rend','dcn','instaboost'])
    main(cli.parse_args())
