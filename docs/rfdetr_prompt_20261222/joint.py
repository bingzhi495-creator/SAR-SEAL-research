"""Last DEV screen, same proposals and frozen probability caches.
Extends decode.CONFIG before initialising workers. Does not read annotations.
"""
import sys
import json
from pathlib import Path
import argparse
import importlib
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
import decode as d
from data import read,digest,save

# Temperature and exponent choices change only instance ordering and alternative inclusion.
POLICIES={
    'b_single':('f_b',.55,'none',1.,.5,2.),
    'b_original':('f_b',.55,'ref',1.,.5,2.),
}
for k,alpha in [('light',.35),('half',.50),('mid',.70),('full',1.)]:
    for j,t in enumerate([.50,.53,.55,.57]):
        POLICIES[k+str(j)]=('f_b',t,'cross',alpha,.5,2.)
for k in ('adaptive','f_c','f_i','softinv','joint','compact','f_a','lattice'):
    POLICIES[k+'_half']=(k,.55,'cross',.5,.5,2.)
for k,ex in [('rawonly',.0),('weak',.25),('strong',.85),('power',1.4)]:
    POLICIES[k+'_q']=('f_b',.55,'cross',.60,ex,2.)
for k in ('lite','qcurve','sure','strict','reliable','up','slim','ref','none','soft','range'):
    POLICIES['alt_'+k]=('f_b',.55,k,.60,.5,2.)

SCREEN=list(POLICIES)
POLICIES.update({
    'weak_one':('f_b',.55,'none',.60,.25,2.),
    'weak_ref':('f_b',.55,'ref',.60,.25,2.),
    'no_native':('invonly',.55,'cross',.60,.25,2.),
    'no_inverse':('polyonly',.55,'cross',.60,.25,2.),
    'score_only':('control',.55,'cross',.60,.25,2.),
})

def load(folder,keys):
    global active
    active=keys
    fields=[]
    for k in keys:
        if k in POLICIES:
            field,t,mode,_,qexp,cexp=POLICIES[k]
            d.CONFIG[k]=(field,qexp,cexp,t,mode)
            fields.append(field)
            d.LOCAL.add(k)
    d.init(folder,list(dict.fromkeys(keys+fields)))

def one(task):
    iid,start,boxes=task
    arms={k:[] for k in active}
    for i,b in enumerate(boxes,start):
        entries=d.prepare(i,b)
        for name in active:
            if name not in entries:continue
            raw,rle,extras=entries[name]
            if name in POLICIES:
                alpha=POLICIES[name][3]
                # Apply the detection temperature after the common .05 alternative eligibility gate.
                raw=min(1.,raw*max(1.e-8,b[4])**(alpha-1))
            arms[name].append((raw,rle,extras))
    table={}
    for name,entries in arms.items():
        kept=[];main=[];rest=[]
        for score,rle,variants in sorted(entries,key=lambda elem:-elem[0]):
            if kept and d.mask.iou([rle],kept,[0]*len(kept)).max()>.60:continue
            main.append((score,rle));kept.append(rle)
            seen={rle['counts']}
            for obj,factor in variants:
                if obj is not None and obj['counts'] not in seen:
                    rest.append((score*factor,obj));seen.add(obj['counts'])
            if len(kept)==100:break
        detections=[dict(image_id=iid,category_id=1,score=s,segmentation=r)
                    for s,r in sorted(main+rest,key=lambda elem:-elem[0])[:100]]
        table[name]=dict(image_id=iid,coco=detections)
    return table

def run(a):
    meta=read(a.folder/'proposals.json')
    pin=digest(a.folder/'proposals.json')
    for net in ('0','1','2','pixel','local'):
        info=read(a.folder/(net+'.json'))
        assert info['proposal']==pin and info['result']==digest(a.folder/(net+'.npy'))
        assert info['geometry']==digest(a.folder/('geometry.npy' if net in '012' else 'native.npy'))
        assert info['qualities']==digest(a.folder/(net+'_q.npy'))
    names=a.names or ['ref','one','f_b','polyblend','joint_alt',*SCREEN]
    assert len(names)==len(set(names))
    tasks=[]
    cursor=0
    for iid,boxes in meta['boxes'].items():
        tasks.append((int(iid),cursor,boxes))
        cursor+=len(boxes)
    assert cursor==meta['meta']['detections']
    a.out.mkdir()
    with ExitStack() as stack:
        outputs={k:stack.enter_context((a.out/(k+'.jsonl')).open('x',encoding='utf8')) for k in names}
        pool=stack.enter_context(ProcessPoolExecutor(a.workers,initializer=load,initargs=(a.folder,names)))
        for idx,result in enumerate(pool.map(one,tasks,chunksize=2),1):
            for k,row in result.items():
                outputs[k].write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            if idx%200==0:print(idx,flush=True)
    save(a.out/'receipt.json',dict(meta=meta['meta'],proposal=pin,source=digest(Path(__file__)),decoder=digest(Path(d.__file__)),
              results={k:dict(config=POLICIES.get(k,d.CONFIG.get(k)),sha256=digest(a.out/(k+'.jsonl'))) for k in names}))
    print(len(names),len(tasks),'verified')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('folder','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--names',nargs='+')
    run(p.parse_args())
