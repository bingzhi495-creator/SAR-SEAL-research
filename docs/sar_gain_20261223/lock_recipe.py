"""Pin the selected HRSID validation recipes, including weights and image inputs.

No access to test annotations. The JSON plan can be shared. Held-out proposals,
receipts, image and prediction manifests themselves remain private.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
OLD = DOCS / 'sar_design_20261222'
COMMON = DOCS / 'rfdetr_prompt_20261222'
NIGHT = DOCS / 'sar_night_20261223'
sys.path.insert(0, str(HERE))
from detect_locked import digest, read, require, SOURCES
sys.path.insert(0, str(COMMON))
from data import NAMES, IMAGES, roster, TRAIN

ARMS = dict(main_quality=['main', .5, .72, .5, .15, 2., 2],
            main_one=['main', .5, 1., .6, .6, 1.5, 0])
IMAGES_ZIP = ('JPEGImages1.zip', 'JPEGImages2.zip')

def files(deep):
    paths = set(SOURCES + [Path(__file__).resolve()])
    for base, stem in [(HERE, 'proposals project shore raster locked_gain score_locked'),
                       (OLD, 'assemble fields native detail_data refined decide'),
                       (NIGHT, 'ship_head boundary'), (COMMON, 'evaluate independent')]:
        paths.update(base / (k+'.py') for k in stem.split())
    if deep:
        paths.add(HERE / 'scale101.py')
    return sorted(paths)

def checkpoint(a, tag):
    require(tag.isidentifier() and tag.isascii(), 'Bad tag')
    return (a.bank if tag.startswith('deep') else a.night)/tag/'ema.pt'

def record(a, recipe):
    specs = read(recipe)
    require([s['category'] for s in specs] == ['single','own','extended'], 'Expected three arms')
    require(len(set(s['name'].lower() for s in specs)) == 3, 'Duplicate name')
    det, tags = set(), set()
    for s in specs:
        require(s['name'].isidentifier() and s['name'].isascii(), 'Invalid arm')
        d,h,b = (s[k] for k in ('detectors','heads','edges'))
        require(all(len(v)>0 and len(set(v))==len(v) for v in (d,h,b)), 'Model list')
        require(('rf' in d)==(s['category']=='extended') and
                (s['category']!='single' or len(d)==len(h)==len(b)==1), 'Category')
        require(s['variant']=='baseline' and s['shift']==0 and s['tta']==4 and s['zoom']==.93
                and s['grid']==['box' if k=='rf' else 'mask' for k in d]
                and s['cut']==(.065 if 'rf' in d else .02) and len(s['weights'])==len(d),
                'Unverified recipe')
        det.update(k for k in d if k!='rf')
        tags.update(h+b)
    tags.update(det)
    names = sorted(det,key=lambda k:(k.startswith('deep'),k))
    src = files(any(k.startswith('deep') for k in det))
    weights = {k:digest(checkpoint(a,k)) for k in sorted(tags)}
    for k in tags:
        p=checkpoint(a,k).parent
        h=read(p/'done.json')['weights'] if k.startswith('m_') else read(p/'train.json')['sha256']
        require(weights[k]==h, 'Changed checkpoint '+k)
    rf = a.work/'heldout_det'
    archive=read(OLD/'results/test_predictions.json')['detector']
    require(read(rf/'detected.json')==archive and archive['roster']==NAMES['test']
            and digest(rf/'rf.json')==archive['results']['rf']['sha256'], 'RF archive changed')
    require(digest(a.manifest)==IMAGES and len(roster(a.root,a.work,'test',a.manifest))==1962,
            'Wrong image-only roster')
    return dict(split='test',previously_evaluated=True,images=1962,train_names=NAMES['train'],
                validation_names=NAMES['val'],roster=NAMES['test'],manifest=IMAGES,
                image_zip={k:digest(a.root/k) for k in IMAGES_ZIP},
                training_annotations=TRAIN,systems=specs,recipe_sha256=digest(recipe),
                arms=ARMS,primary='main_quality',test_detectors=names,weights=weights,
                rf=archive['results']['rf']['sha256'],
                sources={p.relative_to(DOCS).as_posix():digest(p) for p in src},
                metric='COCO segm 0.50:0.95 maxDets 100',paired_draws=1000)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','work','night','bank','manifest','recipe','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    result=record(a,a.recipe)
    with a.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(digest(a.out))
