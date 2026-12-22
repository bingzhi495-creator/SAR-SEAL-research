"""Cross-check compact public results against completed local native exports."""
import argparse
import csv
from pathlib import Path
import sys
import json
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_heads import differences, read, m

GROUPS={'main':18,'sample':16,'offset':6,'fine':35,'cal':36,'stack':25,'cross':9,'single':19,
        'transfer':42,'consensus':25,'joint':27}


def run(a):
    report=dict(groups={},checks={},seeds=[5202,5203],trained=0,dev_scores=0)
    for g,n in GROUPS.items():
        data=read(a.results/(g+'.json'))
        historical=g in ('transfer','consensus','joint')
        shared=g in ('cal','stack','cross','single')
        with (a.results/(g+'.csv')).open() as f:
            rows=list(csv.DictReader(f))
        assert len(data['results'])==len(rows)==n+int(shared)
        assert data['selected_on_dev'] and data['images']==705 and data['annotations']==1782
        baseline='source_base' if historical else 'base'
        seeds=[''] if historical else ['5202','5203']
        scored=[]
        for s in seeds:
            p=a.work/s/g
            ref=read(p/'scores.json')
            assert len(ref)==n
            if g in ('main','sample','offset','fine'):
                train=read(p/'train.json')
                assert train['steps']==(160 if g in ('main','sample') else 735)
                for arm,v in train['arms'].items():
                    assert sha256((p/(arm+'.pt')).read_bytes()).hexdigest()==v['sha256']
                    report['trained']+=1
            if shared:
                ref['fine/base']=read(a.work/s/'fine/scores.json')['base']
            scored.append(ref)
        for row,csvrow in zip(data['results'],rows):
            assert all(csvrow[k]==v if isinstance(v,str) else float(csvrow[k])==v for k,v in row.items())
            arm=row['arm']
            name=arm.split('+',1)[1] if g=='stack' and arm!='base' else arm
            if shared and arm=='base':
                name='fine/base'
            values=[r[name]['metrics'] for r in scored]
            assert len(values[0])==8
            for metric in values[0]:
                assert abs(row[metric]-sum(v[metric] for v in values)/len(values))<1e-9,(g,arm,name,metric)
            if not historical:
                assert row['AP5202']==values[0]['AP'] and row['AP5203']==values[1]['AP']
            if arm==baseline:
                assert row['delta']==row['lo']==row['hi']==0
                continue
            pair=data['paired'][arm+' vs '+baseline]['AP']
            assert all(abs(row[x]-pair[y])<1e-9 for x,y in [('lo','p025'),('hi','p975'),('delta','delta')])
        report['groups'][g]=dict(scored=n*len(seeds),table_rows=len(rows),paired=len(data['paired']))
        report['dev_scores']+=n*len(seeds)
    assert report['dev_scores']==422 and report['trained']==92
    for s in ('5202','5203'):
        for k,r,g in [('direct_plain50','lie_plain50','fine'),('direct_plain65','lie_plain65','cal'),
                      ('ps_plain50','lie_plain50','stack')]:
            root=a.work/s
            left,right=[root/x/'dev'/y/m.STOCK for x,y in (('cross',k),(g,r))]
            check=differences(left,right)
            u,v=[read(root/x/'scores.json')[y]['metrics'] for x,y in (('cross',k),(g,r))]
            check['max_metric_diff']=max(abs(u[t]-v[t]) for t in u)
            report['checks'][s+'/'+k]=check
    report['reserve_scores']=len(read(a.results/'reserve.json')['results'])
    assert report['reserve_scores']==100
    with (a.results/'validation.json').open('x') as f:
        json.dump(report,f,allow_nan=False,indent=2)
        f.write('\n')
    print(report['trained'], report['dev_scores'],report['reserve_scores'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    run(p.parse_args())
