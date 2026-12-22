"""Confirm order and scores on completed, locked exports, without test annotations."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import json


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def check(base,split,pin):
    src=base/split
    lock=json.loads((src/'lock.json').read_bytes())
    assert lock['split']==split and lock['plan']==pin
    summary={}
    for s in ['5202','5203']:
        files=[]
        keys=['stock','shuffle','image_wider']
        for key in keys:
            item=lock['arms'][key+'_'+s]
            path=src/item['file']
            assert h(path)==item['sha256']
            files.append(path)
        seen=set()
        total=0
        updates=[0,0]
        with ExitStack() as stack:
            handles=[stack.enter_context(path.open('rb')) for path in files]
            for batch in zip_longest(*handles):
                assert all(batch)
                a,*rest=map(json.loads,batch)
                assert a['image_id'] not in seen
                seen.add(a['image_id'])
                total+=len(a['coco'])
                for i,b in enumerate(rest):
                    assert {k:v for k,v in a.items() if k!='coco'}=={k:v for k,v in b.items() if k!='coco'}
                    assert len(a['coco'])==len(b['coco'])
                    for left,right in zip(a['coco'],b['coco']):
                        assert (left['image_id'],left['category_id'],left['score'])==(right['image_id'],right['category_id'],right['score'])
                        updates[i]+=int(left['segmentation']!=right['segmentation'])
        assert len(seen)==(705 if split=='dev' else 1962)
        summary[s]=dict(images=len(seen),detections=total,identical_slots_and_scores=True,
                          changed_masks=dict(zip(keys[1:],updates)))
    return dict(lock_sha256=h(src/'lock.json'),seeds=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pin',required=True)
    args=p.parse_args()
    results={sp:check(args.dest,sp,args.pin) for sp in ('dev','test')}
    assert results['test']['lock_sha256']==json.loads((Path(__file__).resolve().parent/'results'/'official.json').read_bytes())['lock_sha256']
    with args.out.open('x',encoding='utf8') as stream:
        json.dump(results,stream,indent=2)
        stream.write('\n')
    print(results['test']['seeds'])
