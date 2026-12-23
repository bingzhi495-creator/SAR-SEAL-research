"""Audit image, annotation and weight identities, then score with the source protocol."""
from pathlib import Path
import argparse, sys
import numpy as np
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'sar_transfer_20261223'
sys.path.insert(0,str(REF))
from assess import digest, read, save, dataset, predictions, evaluate, weights, version
from external_test import data, diagnostics, groups
from boundary_transfer import apply

def training(a):
    split=read(HERE/'results'/('split_'+a.domain+'.json'))['splits']['train']
    records={}
    for k,src in [('det','train_detector.py'),('mask','train_mask.py')]:
        folder=a.local/('fit_'+a.domain+a.suffix+'_'+k)
        p=folder/'train.json'
        rec=read(p)
        meta=rec if k=='det' else rec['samples']
        assert rec['source']==digest(HERE/src)
        assert meta['jpg']==split['jpg'] and meta['images']==split['images']
        assert meta['skipped_empty']==0 and meta.get('boxes',meta.get('positive'))==split['instances']
        assert meta.get('train',meta.get('sha256'))==split['sha256']
        pin=digest(folder/'ema.pt')
        assert pin==rec.get('weights',rec.get('sha256')) and pin!=rec['init']
        records[k]=dict(weights=pin,receipt=digest(p),init=rec['init'])
    return records

def main(a):
    d=a.domain
    isval=a.split=='val'
    records=training(a)
    if isval:
        db,pin=dataset(a.reference,d,'dev')
        base=a.reference/('dev_'+d+'_native')
        reference=read(base/'receipt.json')
        assert reference==read(REF/'results'/('dev_'+d+'_native.json'))['record']
        baseline={k:p for k,h,p in predictions(base,db)}
        systems={'source':baseline['unit_cal'],'source_raw':baseline['unit_raw']}
    else:
        db,pin,recs,preds=data(a.reference,d,profiles=('native',))
        reference=recs['native']
        spec=read(REF/'results'/('offset_'+d+'_test.json'))['systems']['native']
        systems={'source':preds['native_base'],'contour':apply(preds[spec['config']['start']],spec['config']),'cat':preds['cat']}
    check=read(a.local/d/(a.split+'.json'))
    check['info']={}
    assert check==db
    meta=read(HERE/'results'/('split_'+d+'.json'))['splits'][a.split]
    assert meta['sha256']==digest(a.local/d/(a.split+'.json')) and meta['jpg']==reference['jpg']
    paths=['det','mask','both'] if isval else ['both']
    if a.mono:paths+=['both_mono']
    inputs={}
    for v in paths:
        folder=a.local/(d+a.suffix+'_'+a.split+'_'+v)
        receipt=read(folder/'receipt.json')
        assert receipt['jpg']==meta['jpg'] and receipt['roster']==meta['roster']
        assert receipt['params']==reference['params'] and receipt['network']==reference['network']
        assert receipt['source']==digest(HERE/'target.py') and receipt['loader']==reference['source']
        assert receipt['split']==a.split and receipt['domain']==d and receipt['images']==meta['images']
        assert receipt['variant']==v.split('_')[0] and receipt['profile']==('mono' if v.endswith('_mono') else 'native')
        assert receipt['supplied']==(records if v.startswith('both') else {v:records[v]})
        inputs[v]=receipt
        obs={k:p for k,h,p in predictions(folder,db)}
        systems[v]=obs['cal'] if v!='both_mono' else obs['raw']
        if isval:systems[v+('_raw' if v!='both_mono' else '_cal')]=obs['raw' if v!='both_mono' else 'cal']
    boot=weights(db,1500)
    fields={} if isval else groups(a.reference/d,d,db)
    draws={};scores={}
    for name,rows in systems.items():
        stats,draws[name]=evaluate(db,rows,boot)
        errors=diagnostics(db,rows,stats)
        by={k:evaluate(part,rows)[0] for k,part in fields.items()}
        for key in ['images','instances','TP','FP','FN']:
            if fields:assert sum(z[key] for z in by.values())==stats[key]
        scores[name]=dict(metrics=stats,errors=errors,subgroups=by)
        print(name,' '.join(f'{k}={stats[k]:.3f}' for k in ['AP','AP50','AP75','omission','spill']),stats['FP'],stats['FN'],flush=True)
    if not isval:
        assert abs(scores['contour']['metrics']['AP']-spec['metrics']['AP'])<1e-9
        for key,name in [('native_base','source'),('cat','cat')]:
            ref=read(REF/'results'/('test_'+d+'.json'))['systems'][key]['metrics']
            assert ref==scores[name]['metrics']
    for m,v in draws.items():
        pairs={}
        for other,x in draws.items():
            if m==other:continue
            z=v-x
            lo,hi=np.quantile(z[1:],[.025,.975])
            pairs[other]=dict(delta=z[0],low=lo,high=hi)
        scores[m]['paired']=pairs
    print('primary delta',scores['both']['paired']['source'],flush=True)
    results=dict(domain=d,split=a.split,history='Previously evaluated HRSID direct transfer. Fixed primary = both vs source, native calibrated.',
        inputs=inputs,reference=reference,truth=pin,protocol=digest(HERE/'PROTOCOL.md'),training=records,
        versions={k:digest(f) for k,f in [('score',Path(__file__)),('assess',REF/'assess.py'),('errors',REF/'external_test.py')]},
        bootstrap=dict(n=1500,seed=20261223,groups=boot[1].shape[1],unit='image' if d=='ssdd' else 'acquisition group'),
        pycocotools=version('pycocotools'),systems=scores)
    if isval:
        interaction=draws['both']-draws['mask']-draws['det']+draws['source']
        results['interaction']=dict(estimate=interaction[0],interval=np.quantile(interaction[1:],[.025,.975]).tolist())
    save(a.out,results)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',choices=['ssdd','rsdd'],required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--mono',action='store_true')
    p.add_argument('--suffix',default='')
    main(p.parse_args())
