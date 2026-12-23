"""Replay all paired seeds, preserving the single target-domain evaluation unit."""
from pathlib import Path
import sys,math
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate_hull import digest,read,save,document,weights,quality,get,parser

def audit(a,d,i):
    r=a.cache/('r'+str(i))
    path=r/(d+'_test')
    test=read(path/'receipt.json')
    replay=read(path/'replay.json')
    assert replay['receipt']==digest(path/'receipt.json')
    assert replay['extension']==digest(HERE/'repeat.py') and replay['model_lock']==digest(HERE/'results/lock.json')
    assert test['split']=='test' and test['source']==digest(HERE/('vessels.py' if d=='hrs' else 'ssdd.py'))
    ref=read(HERE/'results/training.json')
    entries={}
    for key in (['wide','longmask'] if d=='hrs' else ['weak','clutter','both','fill']):
        folder=r/key
        mask=key in ('longmask','fill')
        train=read(folder/'train.json')
        meta=read(folder/('completion.json' if mask else 'sampling.json'))
        assert meta['source']==ref[key]['source'] and meta['history']==digest(folder/'train.json')
        assert train['source']==ref[key]['driver'] and train['seed']==ref[key]['seed']+101*i
        assert meta['weights']==digest(folder/'ema.pt')==train.get('weights',train.get('sha256'))
        assert meta['train']==ref[key]['train'] and train['init']==ref[key]['init']
        assert all(train[k]==ref[key][k] for k in ['batch','steps'])
        assert (train['samples'] if mask else train)['jpg']==(read(HERE/'results/input.json')['train'] if d=='hrs' else
          read(HERE.parent/'sar_domain_train_20261223/results/split_ssdd.json')['splits']['train'])['jpg']
        assert ([train['encoder_lr'],train['head_lr']] if mask else train['rates'])==ref[key]['lr']
        assert all(math.isfinite(v['loss']) and math.isfinite(v['grad']) for v in train['trace'])
        assert train['trace'][-1]['step']==train['steps']
        assert meta['weights']==(test['models'][key] if d=='hrs' else test['weights'][key+('_mask' if mask else '_det')])
        assert all(meta.get(k)==ref[key].get(k) for k in ['mode','extra_loss','long_pool','eligible'])
        entries[key]=dict(**meta,seed=train['seed'],steps=train['steps'],batch=train['batch'],last=train['trace'][-1])
    if d=='hrs':assert test['gray']==read(a.cache/'vtest/receipt.json')['gray']
    else:
        orig=read(HERE.parent/'sar_repeat_20261223/results'/('ours_ssdd_'+str(i)+'.json'))['run']
        assert all(test['weights']['base_'+b]==orig['train'][b]['weights'] for b in ('det','mask'))
        assert test['jpg']==orig['inference']['jpg']
    return dict(training=entries,prediction=replay)

def metrics(c):
    t=c['metrics'];diag=c['diagnosis']
    allset=diag['all'];near=diag['inshore'];large=diag['large']
    return dict(**{k:t[k] for k in ('AP','AP50','AP75','APs','APm','APl','omission','spill','fgIoU')},
        FP=allset['FP'],FN=allset['FN'],pd10=t['froc']['0.1'],tp_miss=allset['tp_omission'],tp_spill=allset['tp_spill'],
        weak=diag['weak']['TP'],weak_n=diag['weak']['instances'],weak_pd=diag['weak']['recall'],
        large=large['TP'],large_omission=large['gt_omission'],shore_AP=c['by_site']['inshore']['AP'],
        shore_FP=near['FP'],shore_FN=near['FN'],shore_pd10=c['by_site']['inshore']['froc']['0.1'])

def stats(vals):
    if all(x is None for x in vals):return None
    return dict(values=vals,mean=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None)

def run(a):
    d=a.data
    assert a.split=='test'
    src=HERE/'results'/(d+'_test.json');history=read(src)
    db,base,load,shore,pin=get(a)
    assert pin==history['labels']
    boot=weights(db,1500)
    hrs=d=='hrs'
    methods=['base','chosen'] if hrs else list(history['results'])
    acc={k:[] for k in methods};samples={k:[] for k in methods}
    hashes={};receipts={}
    for i in range(3):
        if i:receipts[i]=audit(a,d,i)
        run=a.cache/('r'+str(i))/(d+'_test')
        for k in methods:
            if k=='base':
                if hrs and i:continue
                file=base if i==0 else a.again/('ssdd_r'+str(i)+'_test_both/cal.jsonl')
            else:file=(run if i else a.cache/('fused' if hrs else 'stest'))/(k+'.jsonl')
            if not i:ref=history['hashes'][k]
            elif k!='base':ref=receipts[i]['prediction']['outputs'][k]
            else:ref=read(HERE.parent/'sar_repeat_20261223/results'/('ours_ssdd_'+str(i)+'.json'))['run']['inference']['outputs']['cal']
            assert digest(file)==ref
            hashes[str(i)+'_'+k]=ref
            score,draws=quality(db,document(file),load,shore,boot)
            if not i:assert score==history['results'][k]
            pair=metrics(score)
            acc[k].append(pair);samples[k].append(draws)
            print(d,i,k,round(pair['AP'],4),pair['APl'],pair['FP'],pair['FN'],flush=True)
    for k in receipts[1]['training']:
        assert len({read(HERE/'results/training.json')[k]['weights'],*[r['training'][k]['weights'] for r in receipts.values()]})==3
    results={k:{u:stats([z[u] for z in v]) for u in v[0]} for k,v in acc.items()}
    contra={}
    for k,v in samples.items():
        if k=='base':continue
        delta=np.stack(v)-np.stack(samples['base'])
        contra[k]=dict(AP=stats(delta[:,0].tolist()),interval95=np.quantile(delta[:,1:].mean(0),[.025,.975]).tolist())
    save(a.out,dict(dataset=d,test=digest(src),replay=receipts,results=results,contrasts=contra,hashes=hashes,
          bootstrap=1500,unit='prefix' if hrs else 'image',source=digest(Path(__file__))))
if __name__=='__main__':
    p=parser()
    p.add_argument('--again',type=Path,required=True)
    run(p.parse_args())
