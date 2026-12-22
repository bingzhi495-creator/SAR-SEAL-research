"""Lock selected model, label-free box rule and evaluation arms. No test GT access."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crops import read,save,digest,roster
HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent/'rfdetr_prompt_20261222'
PROFILES={'cnn':('cnn/val','cnn/final.pt'),'scale':('scale/multi','scale/ema.pt'),'rf':('rf/val','rf/ema.pt'),
          'cnn1':('cnn/val_single','cnn/final.pt'),'cnn4':('cnn/val_r4','cnn/final.pt'),
          'scale1':('scale/single','scale/ema.pt'),'scale4':('scale/r4','scale/ema.pt')}
FILES='crops.py phase.py assemble.py fields.py decide.py refined.py detail_data.py native.py det_cnn.py det_cnn_data.py det_cnn_predict.py scale_net.py deploy.py freeze_own.py locked.py'.split()

def plan(a):
    data=read(a.choice)
    selected={}
    weights={'dual1/ema.pt','polish/ema.pt'}
    reports={};keys=set()
    for label,r in data.items():
        k=r['folder']
        val=a.work/k
        source=a.work/r['outputs']
        score=HERE/'results'/(r['outputs']+'.json')
        valid=read(score)
        receipt=read(source/'receipt.json')
        info=read(val/'main'/'fields.json')
        native=read(val/'main_native'/'native.json')
        m=read(val/'boxes.json')['meta']
        assert receipt['proposal']==digest(val/'boxes.json')==info['proposals']
        assert receipt['native']==digest(val/'main_native'/'native.json')
        assert digest(val/'main'/'fields.json')==native['fields']
        assert m==receipt['meta']==info['meta'] and not m['oracle'] and m['split']=='val'
        assert valid['images']==m['images']==552 and valid['annotations']==1912
        assert digest(a.work/'dual1/ema.pt')==info['weights'] and digest(a.work/'polish/ema.pt')==native['weight']
        assert m['sources']==[digest(a.work/(PROFILES[p][0]+'.json'))for p in r['sources']]
        assert m['grid']==['box'if p=='rf'else 'mask'for p in r['sources']]
        assert len(m['weights'])==len(r['sources'])
        keys.update(r['sources'])
        weights.update(PROFILES[p][1]for p in r['sources'])
        assert (label!='own' or 'rf'not in r['sources']) and len(set(r['sources']))==len(r['sources'])
        assert valid['split']=='val' and receipt['source']==digest(HERE/'refined.py')
        assert r['primary'] in r['arms'] and 'coarse' in r['arms'] and 'main' in r['arms']
        values={}
        for arm in r['arms']:
            item=valid['results'][arm]
            assert item['sha256']==receipt['results'][arm]['sha256']==digest(source/(arm+'.jsonl'))
            values[arm]=dict(AP=item['metrics']['AP'],config=receipt['results'][arm]['config'])
        selected[label]=dict(**r,weights=m['weights'],grid=m['grid'],cut=m['cut'],decoder='refined',
                             size=info['size'],zoom=info['zoom'],tta=info['tta'],batch=info['batch'],validation=values)
        reports[r['outputs']]=digest(score)
    assert 'own'in selected
    if 'rf'in keys:weights.update(['rf/selection.json','rf/training.json'])
    assert len(roster(None,a.work,'test',a.manifest))==1962
    files=FILES+(['det_rf.py','det_rf_eval.py','box_eval.py'] if 'rf'in keys else [])
    return dict(systems=selected,metric='COCO segm AP',test='historical JPG, 1962 images, maxDets 100',draws=1000,
          image_list=digest(a.manifest),weights={n:digest(a.work/n) for n in sorted(weights)},
          source={f:digest(HERE/f)for f in files},base={f:digest(PUBLIC/f)for f in ('data.py','evaluate.py','independent.py')},
          val_pins=reports)

def check(work,manifest,doc,pin):
    assert digest(doc)==pin
    cfg=read(doc)
    assert digest(manifest)==cfg['image_list'] and len(roster(None,work,'test',manifest))==1962
    for directory,what in [(work,'weights'),(HERE,'source'),(PUBLIC,'base')]:
        for f,h in cfg[what].items():assert digest(directory/f)==h,f
    for k,h in cfg['val_pins'].items():assert digest(HERE/'results'/(k+'.json'))==h
    return cfg

if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    p=argparse.ArgumentParser()
    for k in ('work','choice','manifest','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if (a.work/'heldout_det').exists():raise FileExistsError('Detection already started')
    save(a.out,plan(a))
    pin=digest(a.out)
    check(a.work,a.manifest,a.out,pin)
    print(pin)
