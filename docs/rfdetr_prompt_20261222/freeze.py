"""Pin the validation decision and verify test inputs before COCO scoring.
Does not read test labels. Files are write-once. Do not run with -O.
"""
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from data import read,digest,save,roster,IMAGES,NAMES
from proposals import SOURCES

ARMS='ref weak_q one weak_one no_native no_inverse score_only weak_ref alt_none alt_ref f_b b_single b_original direct unaligned trio r50 dino polygon local'.split()
PRIMARY='weak_q'
MAIN='ref'
PUBLIC=['refiner_r50_context_full','refiner_r101_context_full','refiner_dinov2_context_full','pixel_raw_context_full']
SCRIPTS='freeze data boxes detector det_dino proposals refine models native_head joint decode evaluate'.split()
SCREENS='r_stage r_search r_local h_search r_grid h_grid rr_grid r_joint rr_joint'.split()

def plan(a):
    w=a.work
    assert len(roster(None,w,'test',a.manifest))==1962
    controls=read(HERE/'results'/'lock_val.json')
    rows=controls['results']
    assert sorted(rows)==sorted(ARMS)
    assert controls['draws']==1000 and controls['base']==MAIN
    screens={s:read(HERE/'results'/(s+'.json'))['results'] for s in SCREENS}
    for s in ['rr_grid','rr_joint']:
        for n in set(screens[s]) & set(ARMS):
            assert rows[n]['sha256']==screens[s][n]['sha256'],(s,n)
    top=max((r['metrics']['AP'],s,n) for s,data in screens.items() for n,r in data.items())
    assert top[1:]==('rr_joint',PRIMARY)
    files=['native1/ema.pt','native1/train.json','rs_test.txt','hf.json']
    for n in SOURCES['rr']:files.extend([n+'.yaml',n+'.pth'])
    files.extend(n+'.pth' for n in PUBLIC)
    private={f:digest(w/f) for f in files}
    t=read(w/'native1/train.json')
    assert t['sha256']==private['native1/ema.pt'] and t['source_sha256']==digest(HERE/'native_head.py')
    return dict(primary=PRIMARY,base=MAIN,arms=ARMS,recipe='rr',views=SOURCES['rr'],floor=.015,batch=32,
        nets=['0','1','2','pixel','local'],rotations=4,metric='COCO segm AP 0.50:0.95',draws=1000,
        test_images=1962,roster=NAMES['test'],image_manifest=IMAGES,private_sha256=private,
        source_sha256={s+'.py':digest(HERE/(s+'.py')) for s in SCRIPTS},
        validation_sha256={s:digest(HERE/'results'/(s+'.json')) for s in [*SCREENS,'lock_val']},
        best_validation=top,shared_val_passed=True)

def prediction(a,cfg):
    w=a.work
    prop=w/'test_rr'/'proposals.json'
    directory=w/'official'
    out=read(directory/'receipt.json')
    meta=read(prop)['meta']
    assert meta==out['meta'] and digest(prop)==out['proposal']
    assert meta['recipe']=='rr' and meta['split']=='test' and meta['roster']==NAMES['test']
    assert meta['floor']==cfg['floor'] and meta['images']==1962
    assert out['source']==cfg['source_sha256']['joint.py'] and out['decoder']==cfg['source_sha256']['decode.py']
    pins={n+'_'+v:n for n,vs in cfg['views'].items() for v in vs}
    assert sorted(meta['sources'])==sorted(pins)
    for k,n in pins.items():
        f=w/'boxes'/'test'/(k+'.json')
        assert digest(f)==meta['sources'][k]
        cache=read(f)
        assert cache['weights']==cfg['private_sha256'][n+'.pth'] and cache['roster']==NAMES['test']
        assert cache['name']==n and k==n+'_'+str(cache['size'])+'_'+str(cache['rotation'])
    for k in cfg['nets']:
        item=read(prop.parent/(k+'.json'))
        assert item['tta']==4 and item['proposal']==out['proposal'] and item['total']==meta['detections']
        if k!='local':
            name=PUBLIC[3 if k=='pixel' else int(k)]
            assert item['weight']==cfg['private_sha256'][name+'.pth']
    dev=read(w/'lock_val'/'receipt.json')['results']
    assert list(out['results'])==ARMS
    for name,row in out['results'].items():
        assert row['config']==dev[name]['config']
        assert digest(directory/(name+'.jsonl'))==row['sha256']
    save(a.receipt,dict(plan=a.pin,images=1962,proposals=meta['detections'],outputs=out['results']))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','manifest','plan'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--pin')
    p.add_argument('--receipt',type=Path)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('requires assertions')
    data=plan(a)
    if not a.pin:
        assert not a.receipt and not (a.work/'boxes'/'test').exists()
        save(a.plan,data)
    else:
        assert digest(a.plan)==a.pin
        import json
        assert read(a.plan)==json.loads(json.dumps(data))
        if a.receipt:prediction(a,data)
    print(digest(a.plan),data['primary'],len(data['arms']))
