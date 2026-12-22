"""Evaluate the three preselected EMA detector profiles on HRSID JPG VAL552.

Run with the CPU environment after det_cnn_predict.py --profile all has finished.
Required arguments: --work CNN_WORK --gt TRAIN_2017_JSON --out PUBLIC_RESULTS_DIR.
No image data, weights or per-image output are copied to the public report.
"""
import argparse
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import box_eval
from box_eval import digest, require


def read(path):
    return json.loads(path.read_bytes())


def audit(args):
    work=args.work
    train=read(work/'final.json')
    inference=read(work/'predict.json')
    require(train['sha256']==digest(work/'final.pt')==inference['weights'],'Checkpoint identity')
    require(train['train_cache']==digest(work/'train/train.json'),'Train cache summary')
    require(train['steps']==8000 and train['batch']==12 and train['init']=='random','Budget')
    require(inference['images']==552 and inference['checkpoint']=='final','Validation population')
    for file,expected in [('det_cnn_data.py',train['data_code']),('det_cnn.py',train['code']),
                         ('det_cnn_predict.py',inference['script'])]:
        require(digest(HERE/file)==expected,'Source changed: '+file)
    require(set(inference['arms'])=={'single','r4','multi'},'Validation profiles')
    summary={}
    for arm,spec in inference['arms'].items():
        pred=work/('val.json' if arm=='multi' else f'val_{arm}.json')
        require(digest(pred)==spec['sha256'],'Prediction SHA256')
        rows=read(pred)
        require(len(rows)==552 and sum(map(len,rows.values()))==spec['scores'],'Prediction counts')
        for boxes in rows.values():
            require(len(boxes)<=100 and all(b[4]>=.005 and all(map(math.isfinite,b)) for b in boxes),
                    'Candidate cap, score or finiteness')
            require(all(a[4]>=b[4] for a,b in zip(boxes,boxes[1:])),'Sorting')
        dest=args.out/('det_cnn_'+arm+'.json')
        if not dest.exists():
            box_eval.run(argparse.Namespace(gt=args.gt,boxes=pred,out=dest))
        result=read(dest)
        require(inference['roster']==result['sorted_names_sha256'] and result['images']==552 and
                result['annotations']==1912 and result['boxes_outside_image']==0,'VAL metrics')
        require(result['boxes_sha256']==spec['sha256'] and result['scoring_sha256']==digest(HERE/'box_eval.py'),
                'Metric evidence changed')
        summary[arm]=dict(file=dest.name,sha256=digest(dest))
    record=dict(train=train,inference=inference,validation_reports=summary,
        data='3090 HRSID JPG training images only. 9127 nonempty COCO raster masks used. No pretrained weights.',
        training='One model. 78% object-biased, 22% random 224 to 512 px square crops, resampled to 320 px. '
                 'D4, intensity gain, clipped visible boxes. Heatmap, box, quality, foreground supervision.',
        val='Val boxes follow raster outer edges [x1,y1,x2,y2]. Main metrics compare to original annotation boxes.',
        timing='Joint export of single, r4 and multi. Includes JPEG read, transforms, network, decoding and fusion. '
               'The first two profiles reuse predictions from the 16-view run and have no separate timing.',
        audit_sha256=digest(Path(__file__)))
    with (args.out/'det_cnn_summary.json').open('x',encoding='utf8') as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write('\n')
    print('verified',len(summary),inference['images_per_second'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','gt','out'):
        p.add_argument('--'+k,type=Path,required=True)
    audit(p.parse_args())
