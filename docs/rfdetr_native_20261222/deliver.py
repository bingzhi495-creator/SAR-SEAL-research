"""Convert the seven completed historical test exports to private COCO arrays.
Only aggregate receipts are placed in the public results directory.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def convert(path,expected,target,report):
    assert h(path)==expected
    seen=set()
    count=0
    if not target.exists():
        with target.open('x',encoding='utf-8',newline='\n') as out,path.open('rb') as f:
            out.write('[')
            for row in map(json.loads,f):
                for d in row['coco']:
                    if count:out.write(',\n')
                    out.write(json.dumps(d,separators=(',',':'),allow_nan=False))
                    count+=1
            out.write(']\n')
    actual=read(target)
    assert type(actual) is list and len(actual)==report['official']['detections']
    i=0
    with path.open('rb') as f:
        for row in map(json.loads,f):
            iid=row['image_id']
            assert iid not in seen
            seen.add(iid)
            for d in row['coco']:
                assert d==actual[i] and d['image_id']==iid and set(d)=={'image_id','category_id','score','segmentation'}
                i+=1
    assert i==len(actual) and len(seen)==1962 and h(path)==expected
    return dict(native_sha256=expected,coco_sha256=h(target),coco_bytes=target.stat().st_size,
                images=len(seen),detections=i,exact_detections_and_order=True,
                native_AP=report['official']['metrics']['AP'])


def run(a):
    test=a.dest/'test'
    official=read(HERE/'results'/'official.json')
    stamp=test/'lock.json'
    plan=HERE/'results'/'plan.json'
    lock=read(stamp)
    assert h(stamp)==official['lock_sha256']
    assert a.pin==lock['plan']==h(plan)==official['selection_sha256']
    assert lock['split']=='test' and set(lock['arms'])==set(official['arms']) and len(lock['arms'])==7
    result={}
    for name,entry in lock['arms'].items():
        source=(test/entry['file']).resolve()
        assert test.resolve() in source.parents
        label=read(plan)['fusion']['candidate'] if name=='fusion' else name
        dest=a.dest/('TEST1962_'+label+'_PRIVATE.coco.json')
        result[label]=convert(source,entry['sha256'],dest,official['arms'][name])
        print(label,result[label]['detections'],flush=True)
    record=dict(plan=a.pin,lock_sha256=h(stamp),scored_file_sha256=h(HERE/'results'/'official.json'),
                split='HRSID PNG TEST1962',exports=result,
                note='Array contents and order compared with the scored JSONL. No second selection.')
    with a.out.open('x',encoding='utf-8') as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('dest','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--pin',required=True)
    run(p.parse_args())
