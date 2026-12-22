"""Offline assertions for the aggregate reports. Optional local input checks via --work."""
from pathlib import Path
import sys,argparse,json,math
from hashlib import sha256
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from data import digest,save,read
from freeze import PRIMARY,MAIN,ARMS,SCREENS
from itertools import product

def eq(x,y):assert abs(x-y)<1.e-8,(x,y)

def check_score(row):
    m=row['metrics']
    assert all(math.isfinite(v) and 0<=v<=100 for v in m.values())
    assert m['AP50']>=m['AP75']>=m['AP90']>=m['AP95']
    assert not row['unsorted_images']

def validate(a):
    folder=HERE/'results'
    def path(name):return folder/(name+'.json')
    def get(name):return read(path(name))
    plan=get('plan')
    assert digest(path('plan'))=='07fc9b28111be58c4e3238fcb0509a16c8d609c0e2465528ce5db1c6b9a173c1'
    assert plan['primary']==PRIMARY and plan['base']==MAIN and plan['arms']==ARMS
    for f,v in plan['source_sha256'].items():assert digest(HERE/f)==v,f
    for s,v in plan['validation_sha256'].items():assert digest(path(s))==v,s
    score=get('official')
    lock=get('lock_val')
    pred=get('predictions')
    assert pred['plan']==digest(path('plan')) and pred['images']==1962
    assert list(pred['outputs'])==ARMS
    seen={}
    table=[]
    for k in SCREENS+['lock_val']:
        prev=len(seen)
        data=get(k)
        assert (data['split'],data['images'],data['annotations'])==('val',552,1912)
        for n,t in data['results'].items():
            check_score(t)
            if t['sha256'] in seen:assert seen[t['sha256']]==t['metrics']
            seen[t['sha256']]=t['metrics']
        name=max(data['results'],key=lambda x:data['results'][x]['metrics']['AP'])
        table.append(dict(name=k,arms=len(data['results']),new_predictions=len(seen)-prev,
                          best=name,AP=data['results'][name]['metrics']['AP']))
    assert sum(r['arms'] for r in table[:-1])==353 and sum(r['new_predictions'] for r in table[:-1])==324
    counts={}
    for split,report,stem,directory,images,annotations in [
        ('val',lock,'lock_val','lock_val',552,1912),('test',score,'official','official',1962,5922)]:
        assert (report['split'],report['images'],report['annotations'])==(split,images,annotations)
        assert report['scoring_sha256']==plan['source_sha256']['evaluate.py']
        assert report['base']=='ref' and report['draws']==1000 and report['metric']=='COCO segm'
        rows=report['results']
        assert sorted(rows)==sorted(ARMS)
        for k,t in rows.items():
            check_score(t)
            if split=='test':assert pred['outputs'][k]['sha256']==t['sha256']
            if a.work:assert digest(a.work/directory/(k+'.jsonl'))==t['sha256']
            for m,d in t['vs_base'].items():eq(t['metrics'][m]-rows[MAIN]['metrics'][m],d['delta'])
        pairs=get('pairs_'+split)
        assert pairs['source_sha256']==digest(path(stem)) and pairs['weights_sha256']==report['weights_sha256']
        for p in pairs['comparisons']:
            for m,d in p['paired'].items():
                eq(d['delta'],rows[p['arm']]['metrics'][m]-rows[p['control']]['metrics'][m])
                assert d['hi']>=d['lo']
        counts[split]=dict(arms=len(rows),paired=len(pairs['comparisons']),images=images,annotations=annotations)
    ind=get('independent')
    main=score['results'][PRIMARY]
    for k in ('sha256','detections','empty_images'):assert ind[k]==main[k]
    assert ind['exact_detections_and_order'] and ind['gt_sha256']==score['gt_sha256']
    for k,v in ind['metrics'].items():eq(v,main['metrics'][k])
    sens=get('sensitivity')
    assert sens['full_sha256']==digest(path('official')) and sens['selection']==get('selection')
    assert sens['selection']['kept']==1959
    for n,item in sens['results'].items():
        eq(item['AP_change_from_full'],item['metrics']['AP']-score['results'][n]['metrics']['AP'])
    if a.work:
        assert digest(a.work/'TEST1962_weak_q_PRIVATE.coco.json')==ind['coco_sha256']
        assert digest(a.work/'official/receipt.json')==ind['receipt_sha256']
        for data in ('lock_val','official'):
            entries=read(a.work/data/'receipt.json')['results']
            for n in ARMS:assert entries[n]['config']==pred['outputs'][n]['config']
    orig=get('native_train')
    assert orig['sha256']==plan['private_sha256']['native1/ema.pt']
    assert orig['cache_sha256']==get('fit_point_5281')['training']['cache_sha256']
    runs=[]
    for seed,kind in product([5281,5282],['spatial','point']):
        tag=kind+'_'+str(seed)
        raw=tag=='spatial_5281'
        fit=None if raw else get('fit_'+tag)
        t=orig if raw else fit['training']
        if not raw:assert fit['source_sha256']==digest(HERE/'repeat.py')
        for k in ('parameters','cache_sha256','kept','steps','batch','peak_lr','source_sha256'):assert t[k]==orig[k]
        assert t['seed']==seed and t['trace'][-1]['step']==2400
        assert all(r['grad_norm']>0 and math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in t['trace'])
        rr=lock if raw else get(tag)
        assert rr['split']=='val' and rr['gt_sha256']==lock['gt_sha256']
        rows=rr['results']
        for n in ('no_native','one','ref'):assert rows[n]['sha256']==lock['results'][n]['sha256']
        aps={n:rows[n]['metrics']['AP'] for n in ('weak_q','no_native','weak_one','polygon')}
        runs.append(dict(tag=tag,seed=seed,parameters=t['parameters'],AP=aps,delta=aps['weak_q']-aps['no_native']))
    checks=dict(locked_plan=digest(path('plan')),official=digest(path('official')),scope='programmatic consistency only',
                source_files=len(plan['source_sha256']),private_files_verified=bool(a.work),
                screening=table,counts=counts,replicas=runs,independent_COCO_metrics_equal=True,
                duplicate_sensitivity_verified=True)
    save(a.out,checks)
    print(checks['counts'],checks['replicas'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path)
    p.add_argument('--out',type=Path,required=True)
    validate(p.parse_args())
