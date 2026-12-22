"""Compare independent forward paths without assuming byte-identical CUDA rounding."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import m


def read(path):
    return json.loads(path.read_bytes())


def differences(path,ref):
    raw=path.read_bytes()
    other=ref.read_bytes()
    report=dict(byte_equal=raw==other,changed_masks=0,images=0,rows=0,changed_pixels=0)
    lines,refs=raw.splitlines(),other.splitlines()
    assert len(lines)==len(refs)
    for a,b in zip(map(json.loads,lines),map(json.loads,refs)):
        assert a['image_id']==b['image_id'] and a['native_ranks']==b['native_ranks']
        report['images']+=1
        assert len(a['coco'])==len(b['coco'])==len(a['native_ranks'])
        for p,q in zip(a['coco'],b['coco']):
            assert p['score']==q['score'] and p['image_id']==q['image_id'] and p['category_id']==q['category_id']==1
            report['rows']+=1
            if p['segmentation']!=q['segmentation']:
                from pycocotools import mask
                report['changed_masks']+=1
                report['changed_pixels']+=int((mask.decode(p['segmentation'])!=mask.decode(q['segmentation'])).sum())
    assert report['images']==705
    return report


def main(a):
    report={}
    gt,_=m.ground_truth(a.root,'dev')
    for seed in ['5202','5203']:
        root=a.work/seed
        fine=read(root/'fine/scores.json')
        cal=read(root/'cal/scores.json')
        verified=dict(original_stock_identical=fine['base']['sha256']==read(a.old/seed/'dev/base/replay.json')['stock_sha256'],
                      repeated={},direct={})
        assert verified['original_stock_identical']
        for key in sorted(set(fine)&set(cal)):
            dirs=[root/g/'dev'/key/m.STOCK for g in ('fine','cal')]
            diff=differences(*dirs)
            diff['delta_AP']=cal[key]['metrics']['AP']-fine[key]['metrics']['AP']
            verified['repeated'][key]=diff
        for item in sorted((root/'replay/dev').glob('*/replay.json')):
            data=read(item)
            assert data['seed']==int(seed) and data['images']==705 and 'equal_to' in data
            dest=item.parent/m.STOCK
            ref=root/data['equal_to']/m.STOCK
            dif=differences(dest,ref)
            rows,digest=m.predictions(dest,{i['id']:[800,800] for i in gt['images']})
            assert digest==data['sha256']
            scores,_=m.coco_score(gt,rows)
            loc=root/data['equal_to']
            check=read(loc.parents[1]/'scores.json')[loc.name]
            assert sha256(ref.read_bytes()).hexdigest()==check['sha256']
            dif['max_metric_diff']=max(abs(scores[k]-v) for k,v in check['metrics'].items())
            verified['direct'][data['name']]=dict(replay=data,metrics=scores,checks=dif)
        assert verified['direct']
        report[seed]=verified
        print(seed,verified['direct'],flush=True)
    with a.out.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','work','old','out']:
        p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
