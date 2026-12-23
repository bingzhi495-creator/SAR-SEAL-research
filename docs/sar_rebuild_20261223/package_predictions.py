"""Gather only already completed predictions into a clean private evaluation directory."""
from pathlib import Path
import argparse,sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from query_data import read,digest,save
ROOT=HERE/'results'
def main(a):
    val=a.split=='val'
    cache=a.bank
    picked=read(ROOT/'discovery_plan.json')
    arm=picked['arm']
    qdir=cache/('v1' if val else 't1')
    qname='q11_60_b1_x1' if val else 'q11'
    qrec=read(qdir/'receipt.json')
    qscore=read(ROOT/('query_validation.json' if val else 'query_test.json'))
    assert qrec['baseline_equal'] and qrec['split']==a.split
    for name in ('ref',qname):
        assert qrec['scores'][name]==qscore['results'][name]['sha256']
    outputs={'ref':(qdir/'ref.jsonl',qrec['scores']['ref']),
             'query':(qdir/(qname+'.jsonl'),qrec['scores'][qname])}
    d=a.discovery
    rec=read(d/(arm+'_'+a.split)/'receipt.json')
    assert rec['source']==picked['mask_program']
    for name,kind in [('discover','plain'),('joint','joint')]:
        outputs[name]=(d/'pred'/(arm+'_'+kind+'.jsonl'),rec['outputs'][kind])
    for tag in ('query','pair','joint','discover'):
        cfg=ROOT/('cal_'+tag+'.json')
        plan=read(cfg)
        if not val:
            c=read(a.cal/(tag+'.receipt.json'))
            assert c['plan']==digest(cfg)
        assert (plan['pred'] if val else c['input'])==outputs['ref' if tag=='pair' else tag][1]
        for name,m in plan['methods'].items():
            key=tag+'_'+name
            outputs[key]=(a.cal/(key+'.jsonl'),m['sha256'] if val else c['scores'][name])
    a.out.mkdir()
    allpins={}
    for k,(f,pin) in outputs.items():
        assert digest(f)==pin
        dest=a.out/(k+'.jsonl')
        with dest.open('xb') as stream:stream.write(f.read_bytes())
        assert digest(dest)==pin
        docs=[json.loads(t)for t in dest.read_bytes().splitlines()]
        assert len(docs)==len({x['image_id'] for x in docs})==(552 if val else 1962)
        archive=a.out/(k+'.json')
        with archive.open('x',encoding='utf8') as stream:json.dump([t for x in docs for t in x['coco']],stream,separators=(',',':'),allow_nan=False)
        allpins[k]=dict(jsonl=pin,coco=digest(archive))
    save(a.out/'receipt.json',dict(split=a.split,systems=allpins,source=digest(Path(__file__))))
    print('VERIFIED',a.split,len(outputs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('bank','discovery','cal','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    main(p.parse_args())
