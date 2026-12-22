"""CPU-only mask construction and ordinal score comparisons. Never reads labels."""
from pathlib import Path
import argparse,json,sys,time
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from pycocotools import mask
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crops import read,digest,save

# field, threshold, exponent on proposal, presence, ordinal, certainty, extra hypotheses
POLICY={
    'box':('area',.50,1,0,0,0,0),'center':('zero',.50,1,0,0,0,0),
    'presence':('area',.50,1,.6,0,0,0),'ordinal':('area',.50,1,.6,1,0,0),
    'certainty':('area',.50,1,0,0,2,0),'base':('area',.50,1,.6,.6,1.5,0),
    'baseline':('area',.50,1,.6,.6,1.5,1),
}
for f in ['vertex','mix','blend','poly','area','tight','loose','inner','broad','snap','zero']:
    POLICY[f]= (f,.50,1,.6,.6,1.5,0)
    POLICY[f+'_alt']=(f,.50,1,.6,.6,1.5,2)
for i,t in enumerate([.39,.43,.47,.53,.57,.61]):
    POLICY['margin'+str(i)]=('mix',t,1,.6,.6,1.5,2)
for name,ex in dict(damp=(.55,.6,.6,1.5),flat=(.35,.5,.7,2),strong=(1.25,1,1,2.5),
                    q=(1.,.5,1.3,1.),simple=(1,0,0,2),sharp=(.55,.1,.35,2.5),
                    soft=(1,.25,.5,.6),det=(1.,0,0,0),mask=(.33,1.,.9,2.),
                    sure=(.75,.5,.6,3.25),rank=(.7,.4,0,1.6)).items():
    POLICY[name]=('mix',.50,*ex,2)
for i in range(1,6):POLICY['extras'+str(i)]=('mix',.50,1,.6,.6,1.5,i)
BASIC=['center','box','presence','ordinal','certainty','base','baseline','zero','vertex','poly','mix','blend','area_alt','mix_alt']

def load(folder,fields,arms):
    global caches,names
    names=arms
    cv2.setNumThreads(1)
    caches=[]
    for f in fields:
        caches.append(tuple(np.load(folder/f/(s+'.npy'),mmap_mode='r') for s in ('p','q','geometry')))

def contour(binary):
    polys=[p.reshape(-1).astype(float).tolist() for p in cv2.findContours(binary.astype('u1'),cv2.RETR_EXTERNAL,
          cv2.CHAIN_APPROX_SIMPLE)[0] if len(p)>=3]
    if not polys:return binary.astype('f')
    return mask.decode(mask.merge(mask.frPyObjects(polys,*binary.shape))).astype('f')
def paint(geo,src,dx,dy,lo,shape):
    x,y,length=geo
    z=length/src.shape[0]
    mat=np.array([[z,0,x-lo[0]+.5*z-.5+dx],[0,z,y-lo[1]+.5*z-.5+dy]],'f')
    return cv2.warpAffine(src,mat,shape,flags=cv2.INTER_LINEAR)
def encode(data,x,y):
    if not data.any():return None
    canvas=np.zeros((800,800),'u1',order='F')
    canvas[y:y+data.shape[0],x:x+data.shape[1]]=data
    v=mask.encode(canvas)
    return dict(size=[800,800],counts=v['counts'].decode('ascii'))

def build(i,b):
    x,y,w=max((g[i] for _,_,g in caches),key=lambda r:r[-1])
    ax=max(0,int(x)-2);ay=max(0,int(y)-2)
    size=(min(800,int(x+w)+3)-ax,min(800,int(y+w)+3)-ay)
    if min(size)<=0:return {}
    lo=(ax,ay)
    q=np.mean([q[i] for _,q,_ in caches],0)
    def view(ch,dx,dy):
        return np.mean([paint(g[i],p[i,ch].astype('f'),dx,dy,lo,size) for p,_,g in caches],axis=0)
    area=view(0,-.5,-.5)
    raw=view(1,0,0)
    vertex=contour(raw>.5)
    high=area>.5
    sure=float(area[high].sum()/max(1.,high.sum()+area[~high].sum()))
    odds=float(q[1:].mean()); pres=float(q[0])
    maps={'area':area,'vertex':vertex,'zero':view(0,0,0),'mix':.67*area+.33*vertex,'blend':.42*area+.58*vertex,
          'poly':raw,'loose':.62*area+.38*contour(raw>.37),'tight':.62*area+.38*contour(raw>.63)}
    want=set(POLICY[k][0]for k in names)
    if 'inner' in want:maps['inner']=.58*area+.42*contour(view(0,0,0)>.2)
    if 'broad' in want:maps['broad']=.4*area+.2*vertex+.4*contour(raw>.42)
    if 'snap' in want:maps['snap']=.5*area+.5*contour((raw+view(0,0,0)*.6)>.65)
    coded={}
    def get(k,t):
        if (k,t)not in coded:coded[k,t]=encode(maps[k]>t,ax,ay)
        return coded[k,t]
    extras={}
    def more(mode):
        if mode in extras:return extras[mode]
        cfg=[('area',.20,.05),('area',.82,.05)]
        if mode in (2,3,4,5):
            factor={2:.014,3:.004,4:.04,5:.01}[mode]
            for j,(dx,dy) in enumerate(((0,.5),(0,-.5),(.5,0),(-.5,0))):
                key='s'+str(j)
                if key not in maps:maps[key]=view(0,dx-.5,dy-.5)
                cfg.append((key,.5,factor))
        if mode in (4,5):cfg.extend([('vertex',.50,.02),('loose',.5,.01),('tight',.5,.01)])
        extras[mode]=[(get(k,t),m)for k,t,m in cfg]
        return extras[mode]
    results={}
    for key in names:
        field,thr,pd,pp,pq,pc,alt=POLICY[key]
        rle=get(field,thr)
        if rle is None:continue
        score=min(1.,b[4]**pd*pres**pp*odds**pq*sure**pc)
        ex=more(alt)if alt and b[4]*sure>=.035 else []
        results[key]=(float(score),rle,ex)
    return results

def one(task):
    iid,start,boxes=task
    allrows=[build(i,b)for i,b in enumerate(boxes,start)]
    table={}
    for key in names:
        ordered=sorted([r[key]for r in allrows if key in r],key=lambda z:-z[0])
        kept=[];main=[];rest=[]
        for s,m,ex in ordered:
            if kept and mask.iou([m],kept,[0]*len(kept)).max()>.60:continue
            main.append((s,m));kept.append(m)
            seen={m['counts']}
            for variant,factor in ex:
                if variant is not None and variant['counts'] not in seen:
                    rest.append((s*factor,variant))
                    seen.add(variant['counts'])
            if len(main)==100:break
        rows=[dict(image_id=iid,category_id=1,score=s,segmentation=r)
              for s,r in sorted(main+rest,key=lambda e:-e[0])[:100]]
        table[key]=dict(image_id=iid,coco=rows)
    return table

def run(a):
    src=a.folder/'boxes.json'
    pin=digest(src)
    db=read(src)
    arms=a.names or (list(POLICY) if a.all else BASIC)
    assert all(k in POLICY for k in arms) and len(set(arms))==len(arms)
    meta=db['meta']
    if meta['oracle'] and meta['split']!='val':raise ValueError('bad split')
    if meta['split']=='test' and not a.names:raise ValueError('provide locked names')
    sources={}
    for f in a.fields:
        record=read(a.folder/f/'fields.json')
        assert record['proposals']==pin and record['meta']==meta
        for k,h in record['cache'].items():assert digest(a.folder/f/k)==h
        sources[f]=digest(a.folder/f/'fields.json')
    tasks=[];offset=0
    for k,rows in db['data'].items():
        tasks.append((int(k),offset,rows))
        offset+=len(rows)
    assert offset==meta['boxes'] and len(tasks)==meta['images']
    a.out.mkdir()
    start=time.perf_counter()
    with ExitStack() as stack:
        output={n:stack.enter_context((a.out/(n+'.jsonl')).open('x',encoding='utf8')) for n in arms}
        pool=stack.enter_context(ProcessPoolExecutor(a.workers,initializer=load,initargs=(a.folder,a.fields,arms)))
        for i,table in enumerate(pool.map(one,tasks,chunksize=3),1):
            for key,item in table.items():output[key].write(json.dumps(item,separators=(',',':'),allow_nan=False)+'\n')
            if i%250==0:print(i,flush=True)
    elapsed=time.perf_counter()-start
    save(a.out/'receipt.json',dict(meta=meta,proposal=pin,caches=sources,elapsed=elapsed,source=digest(Path(__file__)),
        results={n:dict(config=POLICY[n],sha256=digest(a.out/(n+'.jsonl')))for n in arms}))
    print(len(arms),offset,elapsed)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('folder','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fields',nargs='+',default=['main'])
    p.add_argument('--names',nargs='+')
    p.add_argument('--all',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args())
