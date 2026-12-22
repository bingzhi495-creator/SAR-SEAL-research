"""Cross-check final, completed public summaries and private COCO deliveries."""
import argparse
from pathlib import Path
import sys
import json
from hashlib import sha256
import csv
import statistics

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from dashboard import load
from combine import read,SETS,STOCK


def h(p):
    return sha256(p.read_bytes()).hexdigest()


def run(a):
    root=HERE/'results'
    plan=read(root/'plan.json')
    pin=h(root/'plan.json')
    assert a.pin==pin
    assert all(h(HERE/k)==v for k,v in plan['programs'].items())
    entries={}
    groups={}
    identities=set()
    for stage in ['screen','spin','consensus','views','registration','extended']:
        base=root/stage
        doc=read(base/'summary.json')
        rows=doc.get('cases') or doc['results']
        groups[stage]=len(rows)
        with (base/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
            tab=list(csv.DictReader(f))
        if 'cases' in doc:
            ref=doc['ref']
            assert len(tab)==len(rows)+len(doc['comparisons'])
            for record in tab:
                x,y=rows[record['case']],rows[record['control']]
                for key,val in x['mean'].items():
                    assert abs(float(record['mean_'+key])-val)<1e-9
                    assert abs(statistics.mean(i['metrics'][key] for i in x['seeds'].values())-val)<1e-9
                assert abs(float(record['AP_delta'])-x['mean']['AP']+y['mean']['AP'])<1e-9
            for label,item in rows.items():
                identities.add(tuple(c['sha256'] for c in item['seeds'].values()))
                for seed,c in item['seeds'].items():
                    if label in plan['single']:
                        assert c['sha256']==plan['dev'][seed]['id'][label]
                    entries[c['sha256']]=c['metrics']
        else:
            assert len(tab)==len(rows)
            for record in tab:
                x=rows[record['name']]
                assert all(abs(float(record[key])-val)<1e-9 for key,val in x['metrics'].items())
                for key,z in x['comparisons'].items():
                    assert abs(x['metrics']['AP']-rows[key]['metrics']['AP']-z['AP']['delta'])<1e-9
                identities.add((x['sha256'],))
                entries[x['sha256']]=x['metrics']
    best=plan['fusion']['reference']
    assert entries[best]['AP']==max(entries[i[0]]['AP'] for i in identities if len(i)==1)
    totals={}
    for split in ('dev','test'):
        p=a.dest/split
        proof=read(p/'lock.json')
        assert proof['plan']==pin and proof['split']==split and len(proof['arms'])==7
        for arm,info in proof['arms'].items():
            assert h(p/info['file'])==info['sha256']
            if split=='dev':
                assert info['sha256'] in entries
        if split=='dev':assert proof['arms']['fusion']['sha256']==best
        receipts=[read(p/s/view/'verified.json') for s in ('5202','5203') for view in SETS[plan['fusion']['views']]]
        for r in receipts:
            assert r['plan']==pin and r['split']==split and r['images']==(705 if split=='dev' else 1962)
            for arm,values in r['arms'].items():
                assert h(p/str(r['seed'])/r['view']/arm/STOCK)==values['sha256']
                if split=='dev':assert plan['dev'][str(r['seed'])][r['view']][arm]==values['sha256']
        totals[split]=dict(lock_sha256=h(p/'lock.json'),images=receipts[0]['images'],
               verified_detector_views=len(receipts),detector_image_forwards=sum(t['images'] for t in receipts),
               total_worker_seconds=sum(t['seconds'] for t in receipts),windows=sum(t['windows'] for t in receipts))
    official=read(root/'official.json')
    assert official['selection_sha256']==pin and official['lock_sha256']==totals['test']['lock_sha256']
    assert official['images']==1962 and official['annotations']==5922
    assert set(official['arms'])==set(proof['arms'])
    for label,summary in official['groups'].items():
        for split in official['views']:
            for metric,val in summary[split].items():
                expected=statistics.mean(official['arms'][arm][split]['metrics'][metric] for arm in summary['members'])
                assert abs(val-expected)<1.e-9
    exported={}
    for receipt in root.glob('delivered_*.json'):
        item=read(receipt)
        assert item['metrics']==entries[item['stock_sha256']]
        assert item['max_abs_difference']==0 and item['exact_matches_at_50']
        assert h(a.dest/('DEV705_'+item['name']+'_PRIVATE.coco.json'))==item['coco_sha256']
        exported[item['name']]=item['metrics']['AP']
    assert len(exported)==5
    private=read(root/'test_exports.json')
    assert private['plan']==pin and private['lock_sha256']==totals['test']['lock_sha256']
    assert private['scored_file_sha256']==h(root/'official.json')
    for arm,info in proof['arms'].items():
        label=plan['fusion']['candidate'] if arm=='fusion' else arm
        item=private['exports'][label]
        assert item['exact_detections_and_order'] and item['native_sha256']==info['sha256']
        assert item['native_AP']==official['arms'][arm]['official']['metrics']['AP']
        assert h(a.dest/('TEST1962_'+label+'_PRIVATE.coco.json'))==item['coco_sha256']
    assert len(private['exports'])==7
    assert read(root/'coverage.json')['plan']==pin
    assert read(root/'centroids.json')['prediction']==best
    assert read(root/'quality'/'checks.json')['matches50']==read(root/'centroids.json')['matches50']
    assert h(root/'quality'/'fit.json')==h(a.dest/'qfit'/'summary.json')
    pilots={}
    seen=set(identities)
    for stage in ('quality','scale'):
        folder=root/stage
        doc=read(folder/'summary.json')
        assert doc['weights']==read(root/'extended'/'summary.json')['weights']
        assert doc['results'][stage+'_base']['sha256']==best
        assert doc['sources'][stage]['plan']==pin
        with (folder/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
            table=list(csv.DictReader(f))
        assert len(table)==len(doc['results'])
        before=len(seen)
        for rec in table:
            label=rec['name']
            record=doc['results'][label]
            assert all(abs(float(rec[k])-v)<1e-9 for k,v in record['metrics'].items())
            assert h(a.dest/stage/label[len(stage)+1:]/STOCK)==record['sha256']
            assert abs(float(rec['delta'])-record['metrics']['AP']+entries[best]['AP'])<1e-9
            seen.add((record['sha256'],))
        pilots[stage]=dict(rows=len(table),additional_unique=len(seen)-before,
                           maximum_DEV_AP=max(float(rec['AP']) for rec in table))
    load()
    result=dict(plan_sha256=pin,dev_cases_before_deduplication=groups,
                unique_single_recipes=sum(len(key)==2 for key in identities),
                unique_composites=sum(len(key)==1 for key in identities),
                distinct_DEV_digests=len(entries),replays=totals,verified_DEV_coco=exported,
                official_count=len(official['arms']),verified_TEST_coco=len(private['exports']),
                post_lock_DEV_only=pilots,unique_including_pilots=len(seen),
                max_abs_crosscheck_error=max(
                    r[s]['max_abs_difference'] for r in official['arms'].values() for s in official['views']))
    assert result['max_abs_crosscheck_error']<=1.e-9
    with a.out.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pin',required=True)
    run(p.parse_args())
