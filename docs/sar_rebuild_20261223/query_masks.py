"""Factorial replays. Cached, frozen, RF-free mask features from deep_pair."""
import argparse,sys,json
from pathlib import Path
import numpy as np
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'sar_design_20261222'))
from query_data import PINS,read,digest,save
import refined as ref
from pycocotools import mask
SEEDS=(9101,9102,9103)
ARMS=('00','10','01','11')
def hist(a):
    h=read(a.model/'training.json')
    assert h['source']==digest(HERE/'query_net.py') and h['input_source']==digest(HERE/'query_data.py')
    assert len(h['runs'])==12
    return h

def configs(a,meta):
    spec={'ref':('main_quality',2,None,0.)}
    if a.split=='val':
        for bit in (0,1):
            for alt in (0,2):
                name=('_b%d_x%d'%(bit,int(bool(alt))))
                if bit==1 and alt:continue
                spec['ref'+name]=('main_quality' if bit else 'coarse_quality',alt,None,0.)
        for arm in ARMS:
            probs=[]
            for seed in SEEDS:
                key=arm+'_'+str(seed)
                path=a.model/(key+'.npy')
                assert digest(path)==meta['runs'][key]['val']
                q=np.load(path,allow_pickle=False)
                probs.append(q)
                for alpha in (25,60):
                    spec['q%s_%d_s%d'%(arm,alpha,seed)]=('main_quality',2,q,alpha/100.)
            pred=np.mean(probs,axis=0)
            for alpha in (25,60):
                for bit in (0,1):
                    for alt in (0,2):
                        name='q%s_%d_b%d_x%d'%(arm,alpha,bit,int(bool(alt)))
                        spec[name]=('main_quality' if bit else 'coarse_quality',alt,pred,alpha/100.)
    else:
        plan=read(a.plan)
        assert digest(a.plan)==a.pin and digest(a.model/'training.json')==plan['training']
        assert plan['mask_program']==digest(Path(__file__))
        rec=read(a.queries/'receipt.json')
        assert rec['plan']==a.pin
        for arm in sorted(set([plan['arm'],'11'])):
            path=a.queries/(arm+'.npy')
            assert digest(path)==rec['scores'][arm]
            spec['q'+arm]=('main_quality',2,np.load(path,allow_pickle=False),plan['alpha']/100.)
    return spec
def init(folder,spec):
    global matrix
    matrix=spec
    ref.init(folder,'main',['main_quality','coarse_quality'])
def one(item):
    iid,start,boxes=item
    raw=[ref.build(i,b) for i,b in enumerate(boxes,start)]
    answers={}
    for name,(geo,aux,q,a) in matrix.items():
        rows=[]
        for j,group in enumerate(raw):
            if geo not in group:continue
            score,rle,extras=group[geo]
            if q is not None:
                # Blend detector confidence only. No other score exponent, proposal or backup gate changes.
                p=boxes[j][4]
                score=min(1.,score*(max(.001,float(q[start+j]))/p)**(.72*a))
            rows.append((score,rle,extras))
        kept=[];main=[];others=[]
        for s,m,extras in sorted(rows,key=lambda t:-t[0]):
            if kept and mask.iou([m],kept,[0]*len(kept)).max()>.60:continue
            kept.append(m);main.append((s,m))
            if aux:
                seen={m['counts']}
                for r,rate in extras:
                    if r and r['counts'] not in seen:others.append((s*rate,r));seen.add(r['counts'])
            if len(kept)==100:break
        d=dict(image_id=iid,coco=[dict(image_id=iid,category_id=1,score=s,segmentation=m)
            for s,m in sorted(main+others,key=lambda t:-t[0])[:100]])
        answers[name]=json.dumps(d,allow_nan=False,separators=(',',':'))
    return answers
def main(a):
    assert __debug__ and not a.out.exists()
    source=a.folder
    t=read(source/'boxes.json')
    assert digest(source/'boxes.json')==PINS[a.split]
    assert not t['meta']['oracle'] and t['meta']['split']==a.split
    assert t['meta']['grid']==['mask','mask']
    fields=source/'main/fields.json'
    m=read(fields)
    n=read(source/'main_native/native.json')
    assert set(m['weights'])=={'m_iso_8113','m_iso_8112'} and list(n['weights'])==['b_edge_8302']
    assert m['proposals']==PINS[a.split] and n['fields']==digest(fields)
    for f,h in m['cache'].items():assert digest(source/'main'/f)==h
    assert digest(source/'main_native/x.npy')==n['sha256'] and digest(source/'main_native/origin.npy')==n['origin']
    prev=read(source/'pred/receipt.json')
    assert prev['source']==digest(Path(ref.__file__)) and prev['native']==digest(source/'main_native/native.json')
    base=source/'pred/main_quality.jsonl'
    assert digest(base)==prev['results']['main_quality']['sha256']
    tasks=[];i=0
    for iid,rows in t['data'].items():
        tasks.append((int(iid),i,rows))
        i+=len(rows)
    assert i==t['meta']['boxes']==n['boxes']
    spec=configs(a,hist(a))
    for _,_,pred,_ in spec.values():
        if pred is not None:assert len(pred)==i and np.isfinite(pred).all()
    a.out.mkdir()
    with ExitStack() as stack:
        outs={k:stack.enter_context((a.out/(k+'.jsonl')).open('x',encoding='utf8')) for k in spec}
        ref_file=stack.enter_context(base.open(encoding='utf8'))
        pool=stack.enter_context(ProcessPoolExecutor(a.workers,initializer=init,initargs=(source,spec)))
        for j,row in enumerate(pool.map(one,tasks,chunksize=5),1):
            assert json.loads(next(ref_file))==json.loads(row['ref'])
            for k,v in row.items():outs[k].write(v+'\n')
            if j%150==0:print(j,flush=True)
        assert not ref_file.read()
    pins={k:digest(a.out/(k+'.jsonl')) for k in spec}
    assert pins['ref']==digest(base)
    save(a.out/'receipt.json',dict(split=a.split,proposals=PINS[a.split],images=len(tasks),count=i,
        source=digest(Path(__file__)),refined=digest(Path(ref.__file__)),scores=pins,
        baseline_equal=True,weights={**m['weights'],**n['weights']},training=digest(a.model/'training.json')))
    print('VERIFIED',len(pins),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('folder','model','out','plan','queries'):p.add_argument('--'+k,type=Path,required=k in ('folder','model','out'))
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--pin')
    main(p.parse_args())
