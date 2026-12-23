"""Score ONLY a finished DFSS export. Accept either full joint run or A0 receipt.
COCOeval uses original IDs, compressed masks without bbox, and maxDets=100.
The ancillary fixed-score instance metrics count detections with mask IoU >=.50.
They retain all GT, including annotation zero, via greedy one-to-one matching.
"""
import argparse
from collections import Counter,defaultdict
from contextlib import redirect_stdout
from io import StringIO
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT='ca2ec30f30e377aa1667892d0fd69ccb912c09446484478d938525393ea1de7e'
SOURCE='https://github.com/sezginercelik/DFSS/tree/9faf4726f751b16ac85de7497e9d1703a7a7fde0'
ROSTER='6196c0253d195845f80773c5bfc6bb77ad888bb1553cd5df39d8012c167a13ed'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())

def measure(gt,rows):
    # Stable ordering and tie-breaking match COCOeval.
    thresholds=(.10,.30,.50,.76)
    counts={t:Counter() for t in thresholds}
    for i in sorted(gt.getImgIds()):
        anns=gt.imgToAnns[i]
        ground=[gt.annToRLE(q) for q in anns]
        pred=rows[i][:100]
        masks=[r['segmentation'] for r in pred]
        mat=mu.iou(masks,ground,[0]*len(ground)) if masks and ground else np.zeros((len(masks),len(ground)))
        assert np.isfinite(mat).all()
        matched=np.zeros(len(ground),bool)
        for d,r in enumerate(pred):
            ok=np.flatnonzero((mat[d]>=.50)&~matched)[::-1]
            if ok.size:matched[ok[np.argmax(mat[d,ok])]]=True
            for t,c in counts.items():
                if r['score']>=t:
                    c['predictions']+=1
                    c['TP']+=int(bool(ok.size))
        for c in counts.values():c['instances']+=len(ground)
    result=[]
    for t,c in counts.items():
        tp=c['TP']
        fp=c['predictions']-tp
        fn=c['instances']-tp
        assert tp+fn==5922
        result.append(dict(score=t,TP=tp,FP=fp,FN=fn,FA_per_image=fp/1962,Pd=tp/(tp+fn),
                           precision=tp/(tp+fp) if tp+fp else None,FoM=tp/(tp+fp+fn),F1=2*tp/(2*tp+fp+fn)))
    return result

def score(gt_path,folder,k,rec):
    path=folder/(k+'.json')
    assert digest(path)==rec['pred_sha256']
    raw=read(path)
    assert len(raw)==rec['detections']
    with redirect_stdout(StringIO()):gt=COCO(str(gt_path))
    assert len(gt.imgs)==1962 and len(gt.anns)==5922 and gt.getCatIds()==[1]
    assert all(not x.get('iscrowd') and not x.get('ignore') for x in gt.anns.values())
    assert hashlib.sha256('\n'.join(sorted(x['file_name'] for x in gt.imgs.values())).encode()).hexdigest()==ROSTER
    rows=defaultdict(list)
    for r in raw:
        assert set(r)=={'segmentation','image_id','category_id','score'}
        assert r['category_id']==1 and r['image_id'] in gt.imgs and r['segmentation']['size']==[800,800]
        assert isinstance(r['segmentation']['counts'],str) and np.isfinite(r['score'])
        image=rows[r['image_id']]
        assert not image or r['score']<=image[-1]['score']
        image.append(r)
    assert max(map(len,rows.values()))==rec['max_detections'] and len(rows)+rec['empty_images']==1962
    assert np.all(mu.area([r['segmentation'] for r in raw])>0)
    fixed=measure(gt,rows)
    with redirect_stdout(StringIO()):
        dt=gt.loadRes(str(path))
        ev=COCOeval(gt,dt,'segm')
        ev.params.imgIds=sorted(gt.imgs)
        ev.params.catIds=[1]
        ev.params.maxDets=[1,10,100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    result={n:float(100*x) for n,x in zip(['AP','AP50','AP75','APs','APm','APl'],ev.stats)}
    for r in fixed:
        hits=0
        for obj in ev.evalImgs[:1962]:
            if obj is None:continue
            ids=np.array(obj['dtIds'])[np.array(obj['dtScores'])>=r['score']]
            hits+=int(np.isin(obj['gtMatches'][0],ids).sum())
        assert hits==r['TP'],(r,hits)
    prec=ev.eval['precision'][:,:,0,0,-1].mean(1)*100
    assert abs(float(prec.mean())-result['AP'])<1e-8
    result.update(AR100=float(ev.stats[8]*100),AP90=float(prec[8]),AP95=float(prec[9]))
    assert digest(path)==rec['pred_sha256']
    return dict(rec,metrics=result,fixed_mask_iou50=fixed,over100=sum(len(b)>100 for b in rows.values()),
                score_range=[min(r['score'] for r in raw),max(r['score'] for r in raw)])

def main(a):
    assert __debug__ and digest(a.gt)==GT and not a.output.exists()
    meta=read(a.folder/'receipt.json')
    assert meta['source']==SOURCE and meta['images']==1962 and meta['roster']==ROSTER
    joint='dfss' in meta['systems']
    assert set(meta['systems'])==({'dfss','cfar'} if joint else {'cfar'})
    here=Path(__file__).resolve().parent
    script='dfss_infer.py' if joint else 'dfss_repeat_a0.py'
    assert meta['script_sha256']==digest(here/script)
    summary=dict(meta,split='test',gt_sha256=GT,annotations=5922,units='percent for AP and AR, ratios for fixed-score rates',
                 score_source=digest(Path(__file__)),score_pycocotools=importlib.metadata.version('pycocotools'),
                 rule='mask AP, original annotation IDs. Fixed-score TP checked against COCOeval gtMatches. top 100 by raw score before threshold. FP/image and FoM use mask matches.',
                 max_dets=[1,10,100],systems={})
    for k,rec in meta['systems'].items():
        summary['systems'][k]=score(a.gt,a.folder,k,rec)
        print(k,summary['systems'][k]['metrics'],flush=True)
    if a.check:
        ref=read(a.check)
        for k in ref['systems']:
            for field in ('pred_sha256','detections','max_detections','empty_images','metrics','fixed_mask_iou50'):
                assert ref['systems'][k][field]==summary['systems'][k][field],(k,field)
        summary['repeat_verified']=dict(reference=digest(a.check),systems=list(ref['systems']))
    assert digest(a.gt)==GT
    with a.output.open('x',encoding='utf8') as f:json.dump(summary,f,indent=2,allow_nan=False)
    print('VERIFIED',digest(a.output),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('folder','gt','output'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--check',type=Path)
    main(cli.parse_args())
