"""Construct the model/recipe lock from completed training and DEV files only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from combine import SETS,read

EMA={'5202':'011bd30ed056c871be1d61e14d71b3b2b258330a9d20cf2f164ca4a7c4f23c11',
     '5203':'36205b47714057ee24a3916f2bc0d307779ad4aa60e5b39b949bbdf381f31054'}


def h(p):
    return sha256(p.read_bytes()).hexdigest()


def freeze(a):
    singles=['stock','shuffle','image_wider']
    stage,policy=a.chosen.split('_',1)
    meta=read(a.dest/stage/'export.json')
    views=meta['scheme']
    arm=meta['source']
    reference=meta['arms'][policy]['sha256']
    assert read(a.dest/stage/'scores.json')[policy]['sha256']==reference
    programs=['native_cache.py','boundary.py','export.py','locked_run.py','locked_merge.py',
              'official_score.py','combine.py','register.py','freeze.py',
              '../rfdetr_dino_20261222/dino.py','../rfdetr_dino_20261222/readout.py',
              '../rfdetr_dino_20261222/fit_joint.py','../rfdetr_main_20261222/heads_inside.py',
              '../rfdetr_main_20261222/raster.py','../rfdetr_geofield_20261221/real/engine.py',
              '../rfdetr_geofield_20261221/real/metrics.py']
    programs+=['../rfdetr_main_20261222/'+name+'.py' for name in
               ('network','detail','query_quality','experiment')]
    programs+=['../rfdetr_ops_20261222/'+name+'.py' for name in ('source_heads','probe_sources','heads')]
    programs+=['../rfdetr_geofield_20261221/real/train.py','../rfdetr_dino_20261222/subpatch.py']
    plan=dict(models={},dev={},programs={name:h(here/name) for name in programs},
              source='FIT2937 E24 EMA, then FIT2937 two heads and FIT2937 joint sarfit',
              selection='HRSID DEV705 only. Historical official PNG labels for reporting only.',
              checkpoint='sarfit',resolution=624,quality=.65,gain=1.5,cut=-.25,
              single=singles,primary_single='shuffle',patch_tta='image_wider',
              fusion=dict(candidate=a.chosen,arm=arm,policy=policy,views=views,reference=reference),
              population='HRSID PNG historical TEST1962 / 5922 annotations',
              sensitivities=['remove four empty raster instances','image-identity subset 1959 / 5891'],
              rule='COCO segm AP50:95, maxDets 100. Equal mean of independent singles, separate combined score.')
    for seed in ('5202','5203'):
        prior=a.work/seed/'sarfit'
        tr=read(prior/'train.json')
        assert tr['steps']==735 and tr['sites']==['9-sar'] and h(prior/'updates.pt')==tr['sha256']
        assert tr['limit']==2937 and tr['matched']==9256 and tr['seed']==int(seed)
        assert tr['detector_size']==624 and tr['depth']==12 and tr['sensor']=='grid' and tr['rate']==.15
        info=dict(ema=EMA[seed],updates=tr['sha256'],training=h(prior/'train.json'),heads=tr['initial_heads'])
        for kind in ('shuffle','image'):
            head=a.dest/seed/'heads'/kind
            rec=read(head/'train.json')
            assert rec['steps']==1200 and h(head/'net.pt')==rec['sha256']
            info[kind]=rec['sha256']
        plan['models'][seed]=info
        dev=plan['dev'][seed]={}
        for view in SETS[views]:
            versions=read(a.dest/seed/'views'/view/'dev/export.json')['arms']
            dev[view]={arm:versions[arm]['sha256']}
            assert dev[view][arm]==meta['inputs'][seed+'_'+view]
            if view=='id':
                extra=read(a.dest/seed/'spin/id/dev/export.json')['arms']
                for key in singles:
                    assert dev[view].setdefault(key,extra[key]['sha256'])==extra[key]['sha256']
    with a.out.open('x',encoding='utf8') as out:
        json.dump(plan,out,indent=2,allow_nan=False)
        out.write('\n')
    print(h(a.out))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','dest','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--chosen',required=True)
    freeze(p.parse_args())
