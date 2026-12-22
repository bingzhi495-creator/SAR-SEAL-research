"""Cross-check completed aggregate tables, matched training recipes and delivered predictions."""
from pathlib import Path
from hashlib import sha256
from statistics import mean
import argparse
import csv
import json


def read(path):
    return json.loads(path.read_bytes())


def check(a):
    root=Path(__file__).resolve().parent/'results'
    records={}
    catalog={}
    fits={}
    stages={}
    for name in ('final','readout','tuned','boundary','controls','long','finish'):
        d=root/name
        doc=read(d/'summary.json')
        assert doc['images']==705 and doc['annotations']==1782
        assert doc['groups']==28 and doc['draws']==1000 and doc['seed']==20261222
        assert len(doc['metrics'])==8
        reserve=read(d/'reserve.json')
        assert reserve['images']==74 and reserve['annotations']==81 and reserve['groups']==13
        with (d/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(doc['cases'])+len(doc['comparisons'])
        stages[name]=dict(configurations=len(doc['cases']),rows=len(rows))
        for row in rows:
            case=doc['cases'][row['case']]
            for k in doc['metrics']:
                value=mean(s['metrics'][k] for s in case['seeds'].values())
                assert abs(value-case['mean'][k])<1.e-9 and abs(value-float(row['mean_'+k]))<1.e-9
            for k in doc['paired_metrics']:
                seeds=row['common_seeds'].split('|')
                control=doc['cases'][row['control']]['seeds']
                diff=mean(case['seeds'][s]['metrics'][k]-control[s]['metrics'][k] for s in seeds)
                assert abs(diff-float(row[k+'_delta']))<1.e-9
        for tag,item in doc['cases'].items():
            key=(tag,tuple(item['seeds']))
            assert catalog.setdefault(key,item['mean'])==item['mean']
            for seed,value in item['seeds'].items():
                assert records.setdefault(value['sha256'],value['metrics'])==value['metrics']
                assert set(reserve['results'][tag][seed]['metrics'])==set(doc['metrics'])
        if (d/'trained.json').is_file():
            for tag,items in read(d/'trained.json').items():
                for s,stats in items.items():
                    assert fits.setdefault((tag,s),stats)==stats
                    assert stats['steps'] in (96,735)
                    assert stats['matched']==(1134 if stats['steps']==96 else 9256)
                    assert all(g['first_update']>0 for g in stats['groups'].values())
    for s in ('5202','5203'):
        for tag,other in [('sar624','dense624'),('sar624','plain624'),('sar624','shift624'),
                          ('sarfit','nofit'),('dense9','dense')]:
            x,y=fits[tag,s],fits[other,s]
            for k in ('limit','depth','init','order','steps','rate','initial_heads','seed',
                      'sensor','detector_size','dense_weight','matched'):
                assert x[k]==y[k],(s,tag,other,k)
            assert x['groups']['dino']['active_blocks']==list(range(1,13))
            for k,v in y['groups'].items():
                if k!='branch':
                    assert all(x['groups'][k][key]==v[key] for key in ('count','peak'))
            assert x['sites']==['9-sar']
        assert not fits['nofit',s]['sites'] and fits['nofit',s]['limit']==2937
    ensemble={}
    for name in ('ensemble','ensemble_long'):
        doc=read(root/(name+'.json'))
        assert doc['unchanged_mask_multisets'] and doc['images']==705
        for key,item in doc['cases'].items():
            assert item['detections']==70500
            assert ensemble.setdefault(key,item['metrics'])==item['metrics']
            assert records.setdefault(item['sha256'],item['metrics'])==item['metrics']
    receipts={}
    for path in root.glob('delivered_*.json'):
        data=read(path)
        assert data['metrics']==records[data['stock_sha256']] and data['max_abs_difference']==0.
        assert data['exact_detections_and_order'] and data['exact_matches_at_50']
        p=a.work/('DEV705_'+data['name']+'_PRIVATE.coco.json')
        assert sha256(p.read_bytes()).hexdigest()==data['coco_sha256']
        receipts[data['name']]=data['metrics']['AP']
    assert len(receipts)>=3
    checks={}
    for path in root.glob('replay_*.json'):
        item=read(path)
        assert item['exact_ranks_scores_rles'] and item['images']==705
        checks[path.stem]=records[item['reference_sha256']]['AP']
    assert len(checks)>=2
    singles={k[0]:val['AP'] for k,val in catalog.items() if len(k[1])==2}
    results=dict(stages=stages,completed_training_runs=len(fits),distinct_dev_hashes=len(records),
                 paired_single_pass_max=max(singles.items(),key=lambda kv:kv[1]),
                 distinct_fusion_arms_including_prior=len(ensemble),
                 composite_max=max(((k,v['AP']) for k,v in ensemble.items()),key=lambda kv:kv[1]),
                 exact_single_model_replays=checks,verified_local_coco=receipts)
    with a.out.open('x',encoding='utf8') as fp:
        json.dump(results,fp,indent=2,allow_nan=False)
        fp.write('\n')
    print(results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    check(p.parse_args())
