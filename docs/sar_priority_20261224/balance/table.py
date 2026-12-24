"""Build a per-profile CSV and a three-weight summary from fixed measurements."""
from pathlib import Path
import argparse,csv,statistics,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settings import HERE,STUDY,PROFILES
from accuracy import lock,OUT,digest,read,save

def run(export):
    arm=read(OUT/'lock.json')
    assert arm==lock()
    pin=digest(OUT/'lock.json')
    timing=read(OUT/'time.json')['results']
    val=read(OUT/'val.json')['results']
    tests=[read(OUT/('test%d.json'%i)) for i in range(3)]
    for i,r in enumerate(tests):
        assert r['decision']==pin and r['rep']==i and r['split']=='test'
        assert r['labels']==read(STUDY/'results/second0.json')['split']
        assert r['source']==digest(HERE/'accuracy.py') and r['settings']==digest(HERE/'settings.py')
    rows={};data=[]
    for k in PROFILES:
        metrics={}
        for key in tests[0]['results'][k]:
            v=[r['results'][k][key] for r in tests]
            metrics[key]=dict(mean=statistics.mean(v),sd=statistics.stdev(v))
        rows[k]=dict(test=metrics,validation=val[k],timing=timing[k])
        data.append(dict(profile=k,selected=int(k==arm['selected']),val_AP=val[k]['AP'],**timing[k],
                        **{name+'_'+s:d[s] for name,d in metrics.items() for s in ('mean','sd')}))
        print(k,*[format(metrics[m]['mean'],'.3f') for m in ('AP','APl','APm','APs','AP75','shore_AP','shore_FP','shore_FN','large','weak','omission','spill')],format(metrics['AP']['sd'],'.3f'))
    external=STUDY.parent/'sar_compare_20261223/results/reported.json'
    records=read(external)['data']
    families={r['model'].rstrip('*†‡').replace('CAT Mask R-CNN Aug','CAT Mask R-CNN') for r in records}
    assert len(records)==23 and len(families)==18
    reported=dict(sha256=digest(external),n=len(records),family_names=len(families),
       max_reported=max(r['AP'] for r in records),max_method=max(records,key=lambda r:r['AP'])['model'])
    save(OUT/'summary.json',dict(source=digest(Path(__file__)),decision=pin,selected=arm['selected'],
          results=rows,literature=reported,tests=[digest(OUT/('test%d.json'%i)) for i in range(3)]))
    with (export/'balance.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--export',type=Path,required=True)
    run(p.parse_args().export)
