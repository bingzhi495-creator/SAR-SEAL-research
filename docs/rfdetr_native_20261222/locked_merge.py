"""Verify locked single exports then merge the predeclared views once per image."""
import argparse
from hashlib import sha256
from pathlib import Path
from contextlib import ExitStack
from itertools import zip_longest
from concurrent.futures import ProcessPoolExecutor
import json
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from combine import SETS,read,STOCK,encode
from register import registered


def h(p):
    return sha256(p.read_bytes()).hexdigest()


def combine_one(task):
    lines,views,policy=task
    assert all(line is not None for line in lines)
    rows=list(map(json.loads,lines))
    iid=rows[0]['image_id']
    assert all(r['image_id']==iid for r in rows)
    return encode(registered(iid,[r['coco'] for r in rows],views,[policy])[policy])


def run(a):
    plan=read(a.plan)
    assert h(a.plan)==a.pin
    for name,d in plan['programs'].items():assert h(here/name)==d
    combo=plan['fusion']
    tag=combo['arm']
    policy=combo['policy']
    stream=[]
    lock=dict(plan=a.pin,split=a.split,arms={},groups={})
    def add(name,p):
        lock['arms'][name]=dict(file=p.relative_to(a.predictions).as_posix(),sha256=h(p))
    for view in SETS[combo['views']]:
        for s in ('5202','5203'):
            src=a.predictions/s/view
            receipt=read(src/'verified.json')
            assert receipt['split']==a.split and receipt['plan']==a.pin
            assert receipt['seed']==int(s) and receipt['view']==view
            for name,stats in receipt['arms'].items():
                assert stats['sha256']==h(src/name/STOCK)
            if view=='id':
                for name in plan['single']:
                    label=name+'_'+s
                    add(label,src/name/STOCK)
                    lock['groups'].setdefault(name,[]).append(label)
            stream.append((view,src/tag/STOCK))
    out=a.predictions/'fusion'
    out.mkdir()
    with ExitStack() as stack:
        handles=[stack.enter_context(src.open('rb')) for _,src in stream]
        dest=stack.enter_context((out/STOCK).open('xb'))
        pool=stack.enter_context(ProcessPoolExecutor(a.workers))
        jobs=((lines,[v for v,_ in stream],policy) for lines in zip_longest(*handles))
        for i,data in enumerate(pool.map(combine_one,jobs,chunksize=4),1):
            dest.write(data)
            if i%250==0:print('fused',i,flush=True)
        assert all(f.read()==b'' for f in handles)
        assert i==(705 if a.split=='dev' else 1962)
    add('fusion',out/STOCK)
    if a.split=='dev':
        assert lock['arms']['fusion']['sha256']==combo['reference']
    with (a.predictions/'lock.json').open('xb') as f:f.write(encode(lock))
    print('verified',len(lock['arms']),h(a.predictions/'lock.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('plan','predictions'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin',required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--split',choices=['dev','test'],required=True)
    run(p.parse_args())
