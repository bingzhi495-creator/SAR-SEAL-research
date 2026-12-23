"""Cross-check and export this stage's validation ledger. No test files."""
import argparse
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
DATA=HERE/'results'
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
import evaluate as ev

def read(p):
    return json.loads(p.read_bytes(),object_pairs_hook=ev.unique)

def main(bank,out):
    proofs={}
    for p in sorted(DATA.glob('audit_*.json')):
        a=read(p)
        assert a['split']=='val' and a['images']==552 and a['annotations']==1912
        for v in a['checked'].values():
            q=v['independent']
            assert q['exact_detections_and_order'] and len(q['coco_sha256'])==64
            assert max(abs(v['metrics'][k]-z) for k,z in q['metrics'].items())<1e-9
            proofs[v['sha256']]=q['metrics']
    runs=[('cross','cross/'+k) for k in ('base_edge','detail_edge','base_base','detail_base')]
    for matrix in ('pilot','edge_matrix','windows','retain','controls','deep_matrix'):
        runs.extend((matrix,t['name']) for t in read(HERE/(matrix+'.json')))
    assert len(runs)==len(set(r[1] for r in runs))==24
    runs.extend(('diagnostic',n) for n in ('risk1','confirm1','confirm2','polyprobe'))
    rows=[]
    for group,key in runs:
        p=bank/key
        rec=read(p/'pred/receipt.json')
        scores=read(p/'scores.json')
        assert scores['scoring_sha256']==ev.digest(Path(ev.__file__))
        assert (scores['split'],scores['images'],scores['annotations'],scores['groups'])==('val',552,1912,20)
        assert scores['gt_sha256']==ev.JPG_TRAIN and scores['sorted_names_sha256']==ev.SPLITS['val'][3]
        assert rec['meta']['split']=='val' and not rec['meta']['oracle']
        assert set(scores['results'])==set(rec['results'])
        for arm,t in scores['results'].items():
            h=ev.digest(p/'pred'/(arm+'.jsonl'))
            assert h==t['sha256']==rec['results'][arm]['sha256']
            if h in proofs:
                assert all(abs(t['metrics'][k]-z)<1e-9 for k,z in proofs[h].items())
            rows.append(dict(stage=group,validation=key,arm=arm,
                standard_readback_by_identical_hash=int(h in proofs),detections=t['detections'],
                **t['metrics'],sha256=h))
    training=[]
    for tag,src in [('native8501','project.py'),('resize8501','project.py'),
                    ('profile8401','shore.py'),('mean8401','shore.py'),('deep8201','scale101.py')]:
        folder=bank/tag
        meta=read(folder/('done.json' if tag.endswith('8501') else 'train.json'))
        weights=ev.digest(folder/'ema.pt')
        assert meta.get('weights',meta.get('sha256'))==weights
        src_sha=ev.digest(HERE/src)
        assert meta['source']==src_sha or meta.get('sources',{}).get(src)==src_sha
        training.append(dict(tag=tag,sha256=weights,source=src,source_sha256=src_sha,
                        **{k:meta[k] for k in ('seed','variant','steps','batch','parameters')}))
    audited=sum(r['standard_readback_by_identical_hash'] for r in rows)
    with (out/'validation.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary=dict(split='val',images=552,annotations=1912,training=training,
                 system_runs=24,diagnostic_suites=4,validation_readouts=len(rows),
                 distinct_prediction_bytes=len(set(r['sha256'] for r in rows)),
                 readouts_matching_standard_audit=audited,ledger_sha256=ev.digest(out/'validation.csv'),
                 note='Rows include controls and diagnostics. Identical bytes can occur under different names.')
    with (out/'inventory.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(summary,f,indent=2)
        f.write('\n')
    print(len(rows),audited,summary['distinct_prediction_bytes'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('bank','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    main(a.bank,a.out)
