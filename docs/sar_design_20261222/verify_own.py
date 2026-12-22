"""Check public aggregate consistency. With --work also verify local private evidence, never upload it."""
import argparse,sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from dashboard import load,read
R=HERE/'results'
EXPECTED='9a1d30f82dba61e5950ce6bc288660a9690a5811c0c5a29b3b9841a65521d2f1'

def digest(f):
    h=hashlib.sha256()
    with f.open('rb')as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def run(a):
    plan=read(R/'plan.json')
    pin=digest(R/'plan.json')
    assert pin==a.pin
    selection=read(R/'selection.json')
    for directory,items in [(HERE,plan['source']),(HERE.parent/'rfdetr_prompt_20261222',plan['base'])]:
        for name,h in items.items():assert digest(directory/name)==h,name
    cfg,table=load()
    seal=read(R/'test_predictions.json')
    assert seal['pin']==pin==seal['detector']['settings']
    assert seal['detector']['images']==1962 and seal['detector']['split']=='test'
    assert set(cfg)==set(selection)==set(table['test'])==set(table['verified'])==set(table['speed'])=={'own','extended'}
    assert cfg['own']['sources']==['scale'] and cfg['extended']['sources']==['scale','rf']
    def fetch(f):return read(R/(f+'.json'))
    s=fetch('scale_train');d=fetch('dual1');h=fetch('detail_train');rf=fetch('det_rf')
    assert d['init']==s['init'] and s['samples']==fetch('det_cnn_summary')['train']['train_cache']
    assert s['sha256']==plan['weights']['scale/ema.pt']==fetch('scale_infer')['weights']
    assert h['sha256']==plan['weights']['polish/ema.pt'] and d['weights']==plan['weights']['dual1/ema.pt']
    assert rf['training']['ema_sha256']==plan['weights']['rf/ema.pt']
    assert rf['training']['train_split_sha256']==s['train_names']
    assert (s['steps'],d['steps'],h['steps'],rf['training']['steps'])==(5600,4800,2200,8127)
    assert seal['detector']['params']==dict(scale=s['parameters'],rf=rf['total_parameters'])
    checks={}
    for k,v in cfg.items():
        assert all(v[name]==val for name,val in selection[k].items())
        g=fetch('test_'+k)
        independent=fetch('verify_'+k)
        p=v['primary']
        valid=fetch(v['outputs'])
        assert max(valid['results'],key=lambda n:valid['results'][n]['metrics']['AP'])==p
        assert g['draws']==plan['draws'] and g['scoring_sha256']==plan['base']['evaluate.py']
        assert independent['scoring_sha256']==plan['base']['independent.py']
        assert g['gt_sha256']==independent['gt_sha256'] and g['sorted_names_sha256']==independent['sorted_names_sha256']
        assert (independent['images'],independent['annotations'])==(1962,5922)
        assert g['max_dets']==independent['max_dets']==[1,10,100]
        assert all(item['unsorted_images']==0 and 0<item['detections']<=196200 for item in g['results'].values())
        r=g['results'][p]
        assert r['detections']==independent['detections'] and r['empty_images']==independent['empty_images']
        diff=max(abs(r['metrics'][m]-x) for m,x in independent['metrics'].items())
        assert diff<1e-9
        params=s['parameters']+d['params']+h['parameters']+(rf['total_parameters']if k=='extended'else 0)
        assert params==table['speed'][k]['total_parameters']
        checks[k]=dict(arm=p,parameters=params,test_AP=r['metrics']['AP'],detections=r['detections'],
                       max_abs_diff_points=diff,verified_metrics=list(independent['metrics']),arms=len(g['results']))
        if a.work:
            dst=a.work/('official_'+k)
            assert digest(dst/'receipt.json')==independent['receipt_sha256']
            for n,info in g['results'].items():assert digest(dst/(n+'.jsonl'))==info['sha256']
            assert digest(a.work/('HRSID_'+k+'_PRIVATE.coco.json'))==independent['coco_sha256']
    if a.work:
        for name,h in plan['weights'].items():assert digest(a.work/name)==h
        for name,r in seal['detector']['results'].items():
            assert digest(a.work/'heldout_det'/(name+'.json'))==r['sha256']
    pre='cnn_sweep cnn_refine cnn_detail_grid scale_detail duo_detail rf_detail hybrid_detail scalezoom_detail tight_detail'.split()
    later=['rank_val','rank_within']
    def count(files):
        runs=[v['sha256'] for name in files for v in fetch(name)['results'].values()]
        return dict(records=len(runs),unique_prediction_files=len(set(runs)))
    archive=fetch('rank_train')
    assert archive['reference']==valid_own_hash(fetch)
    assert fetch('rank_val')['results']['q0']['sha256']==archive['reference']==fetch('rank_within')['results']['base']['sha256']
    for name,rec in [('rank_val',archive),('rank_within',fetch('rank_swaps'))]:
        for key,row in fetch(name)['results'].items():
            assert rec['predictions'][key[1:] if name=='rank_val' else key]==row['sha256']
            assert row['detections']==archive['detections']
    final=dict(plan=pin,prediction_seal=digest(R/'test_predictions.json'),checked_private_files=bool(a.work),
               validation_before_lock=count(pre),validation_including_ranking=count(pre+later),
               truth_box_diagnostic_excluded=len(fetch('oracle_diagnostic')['results']),systems=checks,
               test_images=1962,test_annotations=5922,test_prefixes=136,
               note='Numerical and hash checks only. Historical test, single training seed per branch.')
    print(json.dumps(final,indent=2))
    if a.out:
        with a.out.open('x',encoding='utf8')as f:json.dump(final,f,indent=2,allow_nan=False)
def valid_own_hash(fetch):
    return fetch('scale_detail')['results']['main_quality']['sha256']
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--pin',default=EXPECTED)
    p.add_argument('--work',type=Path)
    p.add_argument('--out',type=Path)
    run(p.parse_args())
