"""Compare exact-grid residual and coarse predictions on the same proposals."""
from pathlib import Path
import sys,argparse,time,json
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from pycocotools import mask
sys.path.insert(0,str(Path(__file__).resolve().parent))
import decide as d
from crops import digest,save,read
# probabilities on native pixels, native contour votes, vertex threshold, mass from area field.
GEOM={'coarse':(0.,0.,.42,.40),'grid':(1.,0.,.42,1.),'integer':(0.,1.,.5,0.),
      'mean':(.50,.50,.42,.4),'main':(.65,.7,.42,.55),'light':(.3,.3,.42,.4),
      'high':(.7,.75,.5,.38),'wide':(.7,.65,.35,.35),'vfix':(0.,.7,.42,.4),
      'afix':(.65,0.,.42,.4),'mild':(.6,.5,.42,.67),'narrow':(.4,.4,.55,.5)}
# name -> geometry, threshold, detection exponent, presence, quality, confidence, backup mode
NEW={k:(k,.50,1.,.6,.6,1.5,2) for k in GEOM}
for g in ('coarse','mean','main','grid','high','light','integer'):
    NEW[g+'_one']=(g,.50,1.,.6,.6,1.5,0)
for g in ('coarse','mean','main','light'):
    for name,r in dict(raw=(1.,0.,0.,0.),certainty=(1.,0.,0.,2.),trust=(1.,.35,.25,2.5),
                       q=(1.,.5,1.5,1.2),quality=(.72,.5,.15,2.),hard=(1.3,.35,.3,2.1)).items():
        NEW[g+'_'+name]=(g,.50,*r,2)
    for i,t in enumerate((.445,.48,.535,.57)):
        NEW[g+'_t'+str(i)]=(g,t,1.,.6,.6,1.5,2)
    for alt in (1,3,4):
        NEW[g+'_a'+str(alt)]=(g,.5,1.,.6,.6,1.5,alt)
BASE=['coarse','coarse_one','mean','mean_one','main','main_one','light','grid','integer','high','afix','vfix']

def init(folder,source,keys):
    global fields,quality,geo,native,orig,arms
    cv2.setNumThreads(1)
    def get(f,n):return np.load(folder/f/(n+'.npy'),mmap_mode='r')
    fields,quality,geo=[get(source,n)for n in ['p','q','geometry']]
    native,orig=[get(source+'_native',n)for n in ['x','origin']]
    arms=keys

def build(i,b):
    x,y,w=geo[i]
    ax=max(0,int(x)-2);ay=max(0,int(y)-2)
    size=(min(800,int(x+w)+3)-ax,min(800,int(y+w)+3)-ay)
    if min(size)<=0:return {}
    lo=(ax,ay)
    p,v=fields[i].astype('f')
    area=d.paint(geo[i],p,-.5,-.5,lo,size)
    raw=d.paint(geo[i],v,0,0,lo,size)
    pos=area>.5
    sure=float(area[pos].sum()/max(1.,pos.sum()+area[~pos].sum()))
    q=quality[i]
    side=max(b[2]-b[0],b[3]-b[1])
    use=4<=side<=108
    def place(canvas,val):
        dst=canvas.copy()
        a,b=orig[i]
        l,t,r,u=max(ax,a),max(ay,b),min(ax+size[0],a+128),min(ay+size[1],b+128)
        if r>l and u>t:dst[t-ay:u-ay,l-ax:r-ax]=val[t-b:u-b,l-a:r-a]
        return dst
    if use:
        ar=place(area,native[i,0])
        vr=place(raw,native[i,1])
    else:ar,vr=area,raw
    table={'area':area,'corr':ar}
    poly={}
    def binary(rate,threshold):
        if (rate,threshold)not in poly:
            poly[rate,threshold]=d.contour(((1-rate)*raw+rate*vr)>threshold)
        return poly[rate,threshold]
    def geom(key):
        u,v,t,frac=GEOM[key]
        blend=(1-u)*area+u*ar
        vote=binary(v,t)
        if key=='integer' and not use:vote=binary(0,.42)
        return frac*blend+(1-frac)*(.3333333333333333*binary(v,.5)+.6666666666666666*vote)
    # Match the first sweep's broad_alt with the same operation order.
    table['coarse']=.4*area+.2*binary(0,.5)+.4*binary(0,.42)
    if not use:
        for k in GEOM:
            if k not in ('coarse','grid'):table[k]=table['coarse']
    cache={}
    def get(k,t):
        if (k,t)not in cache:
            if k not in table:table[k]=geom(k)
            cache[k,t]=d.encode(table[k]>t,ax,ay)
        return cache[k,t]
    extras={}
    def more(mode):
        if mode in extras:return extras[mode]
        candidates=[('area',.2,.05),('area',.82,.05)]
        if mode>1:
            for j,(dx,dy) in enumerate(((0,.5),(0,-.5),(.5,0),(-.5,0))):
                key='s'+str(j)
                if key not in table:table[key]=d.paint(geo[i],p,dx-.5,dy-.5,lo,size)
                candidates.append((key,.5,.014))
        if mode in (3,4):candidates.extend([('corr',.32,.02),('corr',.7,.02),('integer',.5,.015)])
        if mode==4:candidates.extend([('area',.08,.007),('area',.94,.007)])
        extras[mode]=[(get(k,t),m)for k,t,m in candidates]
        return extras[mode]
    out={}
    for key in arms:
        name,t,db,dp,dq,dc,alt=NEW[key]
        rle=get(name,t)
        if rle is None:continue
        score=float(min(1.,b[4]**db*float(q[0])**dp*float(q[1:].mean())**dq*sure**dc))
        out[key]=(score,rle,more(alt)if alt and b[4]*sure>=.035 else [])
    return out

def one(item):
    iid,start,boxes=item
    allrows=[build(i,b) for i,b in enumerate(boxes,start)]
    table={}
    for k in arms:
        ordered=sorted([r[k] for r in allrows if k in r],key=lambda r:-r[0])
        kept=[];main=[];others=[]
        for s,m,extras in ordered:
            if kept and mask.iou([m],kept,[0]*len(kept)).max()>.60:continue
            kept.append(m);main.append((s,m))
            seen={m['counts']}
            for r,rate in extras:
                if r and r['counts']not in seen:others.append((s*rate,r));seen.add(r['counts'])
            if len(kept)==100:break
        table[k]=dict(image_id=iid,coco=[dict(image_id=iid,category_id=1,score=s,segmentation=m)
              for s,m in sorted(main+others,key=lambda r:-r[0])[:100]])
    return table

def run(a):
    t=read(a.folder/'boxes.json')
    record=a.folder/a.source/'fields.json'
    info=read(record)
    nd=a.folder/(a.source+'_native')
    rec=read(nd/'native.json')
    assert info['proposals']==digest(a.folder/'boxes.json') and not t['meta']['oracle']
    assert rec['fields']==digest(record) and rec['sha256']==digest(nd/'x.npy') and rec['origin']==digest(nd/'origin.npy')
    for f,h in info['cache'].items():assert digest(a.folder/a.source/f)==h
    keys=a.names or (list(NEW)if a.all else BASE)
    if t['meta']['split']=='test':assert a.names and not a.all
    assert len(set(keys))==len(keys)and all(k in NEW for k in keys)
    tasks=[];i=0
    for iid,rows in t['data'].items():
        tasks.append((int(iid),i,rows))
        i+=len(rows)
    assert i==t['meta']['boxes']==rec['boxes']
    a.out.mkdir()
    started=time.perf_counter()
    with ExitStack()as stack:
        sinks={k:stack.enter_context((a.out/(k+'.jsonl')).open('x',encoding='utf8'))for k in keys}
        pool=stack.enter_context(ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.folder,a.source,keys)))
        for idx,table in enumerate(pool.map(one,tasks,chunksize=3),1):
            for k,row in table.items():sinks[k].write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            if idx%250==0:print(idx,flush=True)
    elapsed=time.perf_counter()-started
    save(a.out/'receipt.json',dict(meta=t['meta'],proposal=info['proposals'],native=digest(nd/'native.json'),
        source=digest(Path(__file__)),elapsed=elapsed,
        results={k:dict(config=NEW[k],sha256=digest(a.out/(k+'.jsonl')))for k in keys}))
    print(i,len(keys),elapsed)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('folder','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--source',default='main')
    p.add_argument('--names',nargs='+')
    p.add_argument('--all',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args())
