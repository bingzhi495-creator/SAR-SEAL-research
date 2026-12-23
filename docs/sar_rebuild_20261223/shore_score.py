"""Stratify pinned HRSID instance predictions using only official scene membership.
For new systems use --model TAG FILE SHA256. Compute each COCO slice independently.
"""
import argparse,json,sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from importlib.metadata import version
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from shore_sources import groups
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from evaluate import check_rle

def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def pct(x,y):return 100*x/y if y else None

def area(mask):return int(mu.area(mask)) if mask else 0

def overlap(a,b):
    return area(mu.merge([a,b],intersect=True)) if a and b else 0

def diagnostics(ev,ids,cut):
    tp=det=truth=gt_sum=pr_sum=both=gt_fg=pr_fg=both_fg=0
    for i,r in zip(ids,ev.evalImgs[:len(ids)]):
        if r is None:continue
        assert i==r['image_id'] and not any(r['gtIgnore'])
        ref={j:ev.cocoGt.anns[j]['segmentation'] for j in r['gtIds']}
        chosen={j:ev.cocoDt.anns[j]['segmentation'] for j,s in zip(r['dtIds'],r['dtScores']) if s>=cut}
        truth+=len(ref)
        det+=len(chosen)
        for g,d in zip(r['gtIds'],r['gtMatches'][0]):
            if not d or int(d) not in chosen:continue
            p=chosen[int(d)]
            tp+=1
            gt_sum+=area(ref[g])
            pr_sum+=area(p)
            z=overlap(p,ref[g])
            assert z*3>=area(ref[g])+area(p)
            both+=z
        g_all=mu.merge(list(ref.values())) if ref else None
        p_all=mu.merge(list(chosen.values())) if chosen else None
        gt_fg+=area(g_all)
        pr_fg+=area(p_all)
        both_fg+=overlap(g_all,p_all)
    fp,fn=det-tp,truth-tp
    return dict(images=len(ids),gt=truth,threshold=cut,mask_iou=.5,TP=tp,FP=fp,FN=fn,
                pd=pct(tp,truth),miss_rate=pct(fn,truth),false_discovery=pct(fp,det),fa_per_image=fp/len(ids),
                F1=pct(2*tp,2*tp+fp+fn),FoM=pct(tp,tp+fp+fn),
                tp_omission=pct(gt_sum-both,gt_sum),tp_commission=pct(pr_sum-both,pr_sum),
                fg_omission=pct(gt_fg-both_fg,gt_fg),fg_commission=pct(pr_fg-both_fg,pr_fg),
                fg_iou=pct(both_fg,gt_fg+pr_fg-both_fg),
                paired_pixels=[gt_sum,pr_sum,both],union_pixels=[gt_fg,pr_fg,both_fg])

def one(a,images,system,pin):
    path=Path(system)
    assert sha(path)==pin
    pred=read(path)
    assert isinstance(pred,list) and pred
    all_ids=set(images['inshore'])|set(images['offshore'])
    # Keep mask geometry only. No bbox area substituted for RLE area.
    rows=[]
    for row in pred:
        assert row['category_id']==1 and row['image_id'] in all_ids and np.isfinite(row['score'])
        assert row['segmentation']['size']==[800,800]
        check_rle(row['segmentation']['counts'])
        rows.append({k:row[k] for k in ['image_id','category_id','segmentation','score']})
    out=dict(pred_sha256=pin)
    with redirect_stdout(StringIO()):
        gt=COCO(str(a.root/'annotations/test2017.json'))
        dt=gt.loadRes(rows)
        for group,ids in images.items():
            ev=COCOeval(gt,dt,'segm')
            ev.params.imgIds=ids
            ev.params.catIds=[1]
            ev.params.maxDets=[1,10,100]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            m={k:float(v)*100 for k,v in zip(('AP','AP50','AP75','APs','APm','APl'),ev.stats) if v>=0}
            out[group]=dict(diagnostics(ev,ids,a.threshold),metrics=dict(m,AR100=float(ev.stats[8]*100)))
    assert out['inshore']['gt']+out['offshore']['gt']==5922
    assert sha(path)==pin
    return out

def main(a):
    assert __debug__ and not a.output.exists()
    images,audit=groups(a.root,a.metadata)
    results=dict(source=audit,scorer=sha(Path(__file__)),mapping=sha(HERE/'shore_sources.py'),pycocotools=version('pycocotools'),
                 metric='COCO segm maxDets=100, original annotation IDs. Fixed counts by gtMatches. Rates are percentages except FA per image. Pixel triplets are GT, prediction, intersection. offshore_consistent omits eight images with annotation discrepancies.',
                 systems={})
    models=[]
    if a.baseline:
        ext,own,third=map(Path,a.baseline)
        gain=read(HERE.parent/'sar_gain_20261223/results/historical.json')['checked']
        cat=read(HERE.parent/'sar_compare_20261223/results/cat_index.json')
        for k in ('base_edge','deep_pair','deep_opt'):
            models.append((k,own/(k+'.main_quality.coco.json'),gain[k+'.main_quality']['independent']['coco_sha256']))
        for k in ('cat','cat_base'):models.append((k,ext/(k+'.json'),cat[k]['coco_sha256']))
        for k,d,p in [('cfar','dfss_a0','fast/cfar.json'),('gcba','gcba','gcba.json')]:
            models.append((k,third/p,read(HERE/'results'/(d+'.json'))['systems'][k]['pred_sha256']))
    models+=a.model or []
    assert models and len(set(m[0] for m in models))==len(models)
    for k,path,pin in models:
        system=one(a,images,path,pin)
        results['systems'][k]=system
        print(k,[(round(system[c]['metrics']['AP'],4),system[c]['TP'],system[c]['FP'],system[c]['FN']) for c in images],flush=True)
    with a.output.open('x',encoding='utf8') as f:json.dump(results,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('VERIFIED',sha(a.output),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','metadata','output'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--baseline',nargs=3,metavar=('EXTERNAL','OWN','THIRD'))
    cli.add_argument('--model',nargs=3,action='append',metavar=('TAG','FILE','SHA256'))
    cli.add_argument('--threshold',type=float,default=.30)
    main(cli.parse_args())
