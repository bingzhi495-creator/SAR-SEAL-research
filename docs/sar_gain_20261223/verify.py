"""Verify completed validation arms against the original HRSID GT. Never reads test."""
import argparse, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_night_20261223'))
from night_check import Checker, digest, check, read, token, PRIMARY, independent, strict
import json

def main(a):
    src={}
    for spec in a.run:
        key,path=spec.split('=',1)
        key=token(key)
        check(key not in src,'Duplicate arm')
        path=Path(path)
        p=path/'pred'
        s=read(path/'scores.json')
        r=read(p/'receipt.json')
        gt,names,ni,ng=independent.SPECS['val']
        check((s['split'],s['gt_sha256'],s['sorted_names_sha256'],s['images'],s['annotations'],
               s['max_dets'],s['groups'],s['metric'])==('val',gt,names,ni,ng,[1,10,100],20,'COCO segm'),'Protocol mismatch')
        m=r['meta']
        check(m['split']=='val' and not m['oracle'] and m['roster']==names and m['images']==ni,
              'Unexpected proposals')
        check(s['scoring_sha256']==digest(Path(strict.__file__)), 'Scoring program changed')
        for name,row in s['results'].items():
            check(row['sha256']==digest(p/(token(name)+'.jsonl'))==r['results'][name]['sha256'],'Stale prediction')
        src[key]=dict(pred=p,arms=s['results'],proposal=r['proposal'],receipt_sha256=digest(p/'receipt.json'),
                      scores_sha256=digest(path/'scores.json'))
    a.out.mkdir(parents=True)
    gt=a.root/'annotations/train2017.json'
    ck=Checker(gt,a.out/'private',src)
    diffs={}
    for item in a.pair:
        arm,base=item.split(',')
        def verify(t):
            k,sep,which=t.partition('/')
            return ck.verify(k,which if sep else PRIMARY)
        cmp=ck.contrast(verify(arm),verify(base))
        diffs[item]=cmp
        print('PAIRED',item,cmp['paired']['AP'],flush=True)
    for key,rec in src.items():
        check(digest(rec['pred']/'receipt.json')==rec['receipt_sha256']
              and digest(rec['pred'].parent/'scores.json')==rec['scores_sha256'],'Results changed')
    info=dict(split='val',images=552,annotations=1912,groups=20,draws=1000,primary=PRIMARY,
              gt_sha256=digest(gt),weights_sha256=ck.weight_sha,seed=strict.SEED,checked=ck.checked,
              paired=diffs,scope='Fixed predictions on validation, no adjustment for adaptive selection or training variability.')
    with (a.out/'summary.json').open('x',encoding='utf8') as f:
        json.dump(info,f,indent=2,allow_nan=False)
        f.write('\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','out'):p.add_argument('--'+k,required=True,type=Path)
    for k in ('run','pair'):p.add_argument('--'+k,required=True,nargs='+')
    main(p.parse_args())
