"""Compare all-query validation output with the fresh, selected-query mask readout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from pycocotools import mask
import numpy as np
from multiscale import STOCK


def load(folder,arm):
    raw=(folder/arm/STOCK).read_bytes()
    info=json.loads((folder/'export.json').read_bytes())
    meta=info['arms'][arm] if arm else info
    assert sha256(raw).hexdigest()==meta['sha256']
    return meta['sha256'],map(json.loads,raw.splitlines())


def check(before,after,split):
    orig,left=load(before/split,'')
    new,right=load(after/split,'stock')
    count=images=changed=pixels=0
    d=0.
    for a,b in zip(left,right):
        assert a.keys()==b.keys() and all(a[k]==b[k] for k in a if k!='coco')
        assert len(a['coco'])==len(b['coco'])
        images+=1
        for x,y in zip(a['coco'],b['coco']):
            assert x['image_id']==y['image_id'] and x['category_id']==y['category_id']
            d=max(d,abs(x['score']-y['score']))
            count+=1
            if x['segmentation']!=y['segmentation']:
                changed+=1
                pixels+=int(np.count_nonzero(mask.decode(x['segmentation'])!=mask.decode(y['segmentation'])))
    assert images==(705 if split=='dev' else 74)
    assert next(left,None) is next(right,None) is None
    return dict(original=orig,replay=new,images=images,detections=count,identical_ranks=True,
                different_masks=changed,changed_pixels=pixels,max_abs_score_difference=d)


def main(a):
    report={}
    for base,target in a.pairs:
        by_seed={}
        for seed in ['5202','5203']:
            folder=a.work/seed
            def read(p):
                return json.loads((folder/p/'scores.json').read_bytes())
            original=read(base)['dev']['metrics']
            replay=read(target)['stock']['metrics']
            error={k:replay[k]-original[k] for k in original}
            by_seed[seed]=dict(dev_metric_deltas=error,**{s:check(folder/base,folder/target,s)
                                    for s in ['dev','rsdd']})
        report[base+' vs '+target]=by_seed
    with a.out.open('x',encoding='utf8') as fp:
        json.dump(report,fp,allow_nan=False,indent=2)
        fp.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pair',dest='pairs',nargs=2,action='append',required=True)
    main(p.parse_args())
