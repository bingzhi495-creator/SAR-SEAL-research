"""Pick the operating recipes on validation and audit all local fine-tuning records."""
from pathlib import Path
import argparse,json,hashlib,math
HERE=Path(__file__).resolve().parent
RES=HERE/'results'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2,allow_nan=False)
def summarize(root):
    report={}
    for k in ('reg','wide','view','normalmask','longmask','weak','clutter','both','fill'):
        folder=root/k
        mask=k in ('normalmask','longmask','fill')
        ssdd=k in ('weak','clutter','both','fill')
        t=read(folder/'train.json')
        rec=read(folder/('completion.json' if mask else 'sampling.json'))
        if ssdd:
            spec=read(HERE.parent/'sar_domain_train_20261223/results/split_ssdd.json')['splits']['train']
        else:spec=read(RES/'input.json')['train']
        assert rec['history']==sha(folder/'train.json')
        assert rec['source']==sha(HERE/('completion.py' if mask else 'detector.py'))
        assert t['source']==sha(HERE.parent/'sar_domain_train_20261223'/('train_mask.py' if mask else 'train_detector.py'))
        assert t['seed']==(9513 if mask else 9201)
        assert t['batch']==(16 if mask else 8)
        assert t['steps']==((1800 if ssdd else 1000) if mask else (2200 if ssdd else 1600))
        assert rec['weights']==sha(folder/'ema.pt')==t.get('weights',t.get('sha256'))!=t['init']
        assert rec['train']==spec['sha256'] and spec['jpg']==(t['samples'] if mask else t)['jpg']
        assert t['trace'][-1]['step']==t['steps'] and all(math.isfinite(x['grad']) and math.isfinite(x['loss']) for x in t['trace'])
        assert not mask or rec['extra_loss']==(k!='normalmask')
        report[k]=dict(**rec,domain='ssdd' if ssdd else 'hrs',seed=t['seed'],batch=t['batch'],steps=t['steps'],
                init=t['init'],lr=[t['encoder_lr'],t['head_lr']] if mask else t['rates'],
                input_images=spec['images'],objects=spec['instances'],empty=(t['samples'] if mask else t)['skipped_empty'],
                initial=t['trace'][0],final=t['trace'][-1],driver=t['source'])
    assert len(set(r['weights'] for r in report.values()))==len(report)
    return report

def lock(a):
    ht=read(RES/'grid.json')
    st=read(RES/'ssdd_val.json')
    assert ht['source']==sha(HERE/'fusion.py') and ht['extension']['source']==sha(HERE/'vessels.py')
    assert st['split']=='val' and st['scoring']==sha(HERE/'evaluate_hull.py')
    assert len(st['results'])==8 and len(ht['results'])==75
    first=ht['results'][0]['metrics']
    chosen=max([r for r in ht['results'] if r['metrics']['AP']>=first['AP']-.20],
               key=lambda r:(r['metrics']['APl'],r['metrics']['AP']))
    assert chosen==ht['selected']
    spec=chosen['settings']
    # Retain the chosen variant, a pure confidence control and matched training controls.
    # When a validation tie selects score-only, separately show the best new branch.
    h=spec
    if not h['key']:
        h=max([r for r in ht['results'] if r['settings']['key'] and r['metrics']['AP']>=first['AP']-.20],
               key=lambda r:(r['metrics']['APl'],r['metrics']['AP']))['settings']
    det,m=h['key'].split('_')
    settings={'chosen':spec,'scores':dict(key=None,level=0,boost=3)}
    for d in ['original','reg','view','wide']:
        settings[d]=dict(h,key=d+'_'+m)
    for g in ['source','normalmask','longmask']:
        settings[g]=dict(h,key=det+'_'+g)
    unique={};alias={}
    for k,c in settings.items():
        name=next((n for n,r in unique.items() if r==c),k)
        unique[name]=c;alias[k]=name
    winner=max(st['results'],key=lambda k:st['results'][k]['metrics']['AP'])
    result=dict(hrs=unique,aliases=alias,reference_extension=h,ssdd_selected=winner,
        ssdd=[k for k in st['results'] if k!='base'],fusion=ht['source'],
        validation={f:sha(RES/f) for f in ('ssdd_val.json','grid.json','training.json')},
        sources={f:sha(HERE/f) for f in ('vessels.py','fusion.py','ssdd.py','evaluate_hull.py','diagnose.py','lock.py')},
        protocol=sha(HERE/'PROTOCOL.md'),selection='HRSID APl within 0.20 AP of reference. SSDD AP. Remaining methods are controls.')
    write(a.out,result)
    print(result['hrs'],result['ssdd_selected'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train',action='store_true')
    a=p.parse_args()
    if a.train:write(a.out,summarize(a.cache))
    else:lock(a)
