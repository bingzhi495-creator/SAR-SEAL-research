"""Compare native refinement, mask ranking and alternative hypotheses on the same proposals.
Run with CPU Python. No label input. See SOURCES.md for the RSI4EO reference settings.
"""
import sys,argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import numpy as np
from pycocotools import mask
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import read,digest,save

# field, quality exponent, certainty exponent, threshold, alternative family
CONFIG={
    'r50':('first',.5,2,.55,'none'),'unaligned':('wrong',.5,2,.55,'none'),
    'trio':('raw',.5,2,.55,'none'),'dino':('last',.5,2,.55,'none'),
    'direct':('pixel',0,0,.55,'none'),'one':('pixel',.5,2,.55,'none'),
    'ref':('pixel',.5,2,.55,'ref'),'rank':('pixel',.5,3,.55,'ref'),
    'low':('pixel',.5,2,.47,'ref'),'high':('pixel',.5,2,.62,'ref'),
    'soft':('pixel',.5,2,.55,'soft'),'range':('pixel',.5,2,.55,'range'),
    'pixelonly':('corrected',.5,2,.55,'ref'),'tilt':('pixel',.5,2,.55,'tilt'),
    'cross':('pixel',.5,2,.55,'cross'),'shape':('pixel',.5,2,.55,'shape'),
    'local':('local',.5,2,.55,'none'),'polygon':('polygon',.5,2,.55,'none'),
    'blend':('blend',.5,2,.55,'ref'),'polyblend':('polyblend',.5,2,.55,'ref'),
    'gate':('gate',.5,2,.55,'ref'),'aux':('pixel',.5,2,.55,'aux'),
    'aux_one':('gate',.5,2,.55,'none'),'combined':('gate',.5,2,.55,'combined'),
    'symmetric':('pixel',.5,2,.55,'symmetric'),'edge':('pixel',.5,2,.55,'edge'),
}
LOCAL={'local','polygon','blend','polyblend','gate','aux','aux_one','combined'}

LOCAL_MORE={
    'mix10':(.10,.50),'mix20':(.20,.50),'mix30':(.30,.50),'mix40':(.40,.50),
    'loose':(.30,.35),'tight':(.30,.65),'firm':(.40,.60)}
for name in LOCAL_MORE:
    CONFIG[name]=(name,.5,2,.55,'ref')
CONFIG.update({
    'roundtrip':('poly_inv',.5,2,.55,'ref'),'joint':('joint',.5,2,.55,'ref'),
    'joint_one':('joint',.5,2,.55,'none'),'joint_alt':('joint',.5,2,.55,'cross'),
    'extra':('polyblend',.5,2,.55,'cross'),'scale':('polyblend',.5,2,.5,'cross'),
    'reserve':('polyblend',.5,2,.55,'slim'),'post':('polyblend',.5,2,.55,'post'),
    'centric':('polyblend',1.,2,.55,'cross'),'quality':('polyblend',2.,2,.55,'cross'),
    'reliable':('polyblend',.5,2,.55,'reliable'),'contrast':('polyblend',.5,2.5,.55,'cross'),
    'sure':('polyblend',.5,2,.55,'sure'),'small':('polyfit',.5,2,.55,'cross'),
    'shiftlite':('polyblend',.5,2,.55,'lite'),'shiftup':('polyblend',.5,2,.55,'up'),
    'strict':('polyblend',.5,2,.55,'strict'),'strong':('polyblend',.5,2,.55,'strong'),
    'partial':('polyblend',.5,2,.55,'partial'),'qcurve':('polyblend',.5,2,.55,'qcurve')})
LOCAL.update([n for n,cfg in CONFIG.items() if cfg[0] in ('polyblend','polyfit','joint','poly_inv') or n in LOCAL_MORE])

# Blend samples from the raw field at +0.5 onto integer polygon vertices.
FUSION={'a':(.18,.14,.17),'b':(.16,.19,.21),'c':(.10,.23,.18),
        'd':(.14,.25,.26),'e':(.25,.17,.16),'f':(.24,.21,.24),
        'g':(.23,.19,.28),'h':(.18,.34,.19),'i':(.26,.14,.20),
        'j':(.20,.22,.12),'k':(.20,.22,.30),'l':(.14,.22,.36)}
RANK={'sqrt':0,'hi':1,'power':2,'sat':3,'confident':4,'size':5,'trust':6,'scaleq':7,
      'cap':8,'gap':9,'focus':10,'prudent':11,'quality2':12,'harbor':13,'risk':14}
for key in FUSION:CONFIG['f_'+key]=('f_'+key,.5,2,.55,'cross')
for key in RANK:CONFIG['q_'+key]=('joint',.5,2,.55,'cross')
for j,t in enumerate([.44,.48,.50,.52,.57,.60]):
    CONFIG['t_'+str(j)]=('joint',.5,2,t,'cross')
for key in ('adaptive','lattice','contour','softinv','boxonly','ensemble','compact','pixelmix','reverse'):
    CONFIG[key]=(key,.5,2,.55,'cross')
LOCAL.update(k for k in CONFIG if k.startswith(('q_','t_','f_')))
OTHER={'invonly','polyonly','control','adaptive','lattice','contour','softinv','boxonly','ensemble','compact','pixelmix','reverse'}
for key in ('invonly','polyonly','control'):CONFIG[key]=(key,.5,2,.55,'none')
LOCAL.update(OTHER)

def init(root,keys):
    global names,arrays,q,geo,rawgeo,local
    cv2.setNumThreads(1)
    names=keys
    local=any(k in LOCAL for k in names)
    def get(key):return np.load(root/(key+'.npy'),mmap_mode='r')
    arrays={key:get(key) for key in ['0','1','2','pixel']+(['local'] if local else [])}
    q=np.stack([get(x+'_q') for x in '012'])
    geo=get('geometry')
    rawgeo=get('native')

def probability(window,scale,off):
    x,y,w=scale
    x0,y0,x1,y1=window
    z=w/256
    mat=np.array([[z,0,x-x0+.5*z-.5+off],[0,z,y-y0+.5*z-.5+off]],'f')
    return lambda a:cv2.warpAffine(a.astype('f'),mat,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR)

def quantize(binary):
    shapes=cv2.findContours(np.ascontiguousarray(binary,dtype='u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    polys=[p.reshape(-1).astype(float).tolist() for p in shapes if len(p)>=3]
    if not polys:return binary
    return mask.decode(mask.merge(mask.frPyObjects(polys,*binary.shape))).astype(bool)

def prepare(i,box):
    x,y,w=geo[i]
    a,b,_=map(int,rawgeo[i])
    rect=(max(0,min(a,int(np.floor(x))-3)),max(0,min(b,int(np.floor(y))-3)),
          min(800,max(a+128,int(np.ceil(x+w))+3)),min(800,max(b+128,int(np.ceil(y+w))+3)))
    x0,y0,x1,y1=rect
    paste=probability(rect,geo[i],-.5)
    data=[arrays[k][i,0].astype('f') for k in '012']
    combined=(data[0]+data[1]+2*data[2])*.25
    p=paste(combined)
    quality=float((q[0,i]+q[1,i]+2*q[2,i])*.25)
    def place(src,base):
        m=base.copy()
        l,t,r,u=max(x0,a),max(y0,b),min(x1,a+128),min(y1,b+128)
        m[t-y0:u-y0,l-x0:r-x0]=src[t-b:u-b,l-a:r-a]
        return m
    c=place(arrays['pixel'][i,0],p)
    z=(c+p)*.5
    maps={'raw':p,'pixel':z,'corrected':c}
    if 'r50' in names:maps['first']=paste(data[0])
    if 'dino' in names:maps['last']=paste(data[2])
    if 'unaligned' in names:maps['wrong']=probability(rect,geo[i],0)(combined)
    if local:
        side=max(box[2]-box[0],box[3]-box[1])
        if 4<=side<=110 and box[4]>=.035:
            n=place(arrays['local'][i,0],z)
            v=place(arrays['local'][i,1],z)
            poly=quantize(v>.5).astype('f')
            old=z>.55
            similarity=(old&(n>.5)).sum()/max(1,(old|(n>.5)).sum())
            alpha=float(np.clip((similarity-.65)*.8,0,.22))
            maps.update(local=n,polygon=poly,blend=.8*z+.2*n,polyblend=.8*z+.2*poly,
                        gate=(1-alpha)*z+alpha*(n*.55+poly*.45))
        else:
            maps.update({k:z for k in ('local','polygon','blend','polyblend','gate')})
        if any(k in LOCAL_MORE or k.startswith('f_') or k in OTHER or CONFIG[k][0] in ('polyfit','joint','poly_inv') for k in names):
            if 4<=side<=110 and box[4]>=.035:
                maps['polyfit']=(.66*z+.34*poly) if side<55 else .87*z+.13*poly
                for key,(alpha,thr) in LOCAL_MORE.items():
                    if key not in names:continue
                    candidate=poly if thr==.5 else quantize(v>thr).astype('f')
                    maps[key]=z*(1-alpha)+alpha*candidate
                wrong=probability(rect,geo[i],0)(combined)
                # Predict an integer-outline mask, quantize it in the annotation grid.
                inv=quantize(wrong>.22).astype('f')
                maps['poly_inv']=.72*z+.28*inv
                maps['joint']=.60*z+.23*poly+.17*inv
                for key,(alpha,beta,gamma) in FUSION.items():
                    if 'f_'+key in names:
                        maps['f_'+key]=(1.-alpha-beta)*z+alpha*poly+beta*quantize(wrong>gamma)
                if OTHER.intersection(names):
                    maps['control']=z
                    maps['invonly']=.81*z+.19*quantize(wrong>.21)
                    maps['polyonly']=.84*z+.16*poly
                    factor=.38 if side<58 else .2
                    maps['adaptive']=(1-factor)*z+factor*(.57*poly+.43*inv)
                    maps['lattice']=.6*z+.4*quantize((.5*v+.5*wrong)>.355)
                    maps['contour']=.65*z+.35*quantize((.7*v+.3*wrong)>.41)
                    soft=sum(quantize(wrong>t).astype('f') for t in (.13,.19,.25,.31))*.25
                    maps['softinv']=.6*z+.20*poly+.20*soft
                    maps['boxonly']=.6*z+.4*soft
                    maps['ensemble']=.46*z+.22*poly+.17*soft+.15*quantize((.5*v+.5*wrong)>.355)
                    maps['compact']=.7*z+.15*soft+.15*poly
                    maps['pixelmix']=.45*c+.15*p+.20*poly+.20*soft
                    maps['reverse']=.45*p+.15*c+.20*poly+.20*soft
            else:
                maps.update({key:z for key in ['polyfit','joint','poly_inv',*LOCAL_MORE,*OTHER,*['f_'+x for x in FUSION]]})
    canvas=np.zeros((800,800),'u1',order='F')
    cache={}
    def encode(key,threshold):
        token=(key,threshold)
        if token not in cache:
            binary=maps[key]>threshold
            value=None
            if binary.any():
                canvas[y0:y1,x0:x1]=binary
                rle=mask.encode(canvas)
                value=dict(size=[800,800],counts=rle['counts'].decode('ascii'))
            cache[token]=value
        return cache[token]
    certs={}
    def certainty(key):
        if key not in certs:
            field=maps[key]
            flag=field>.55
            certs[key]=float(field[flag].sum()/max(1.e-6,flag.sum()+field[~flag].sum()))
        return certs[key]
    extras={}
    def alternatives(mode):
        if mode in extras:return extras[mode]
        configs=[] if mode=='none' else [('raw',.20,.05),('raw',.85,.05)]
        if mode=='soft':configs=[('pixel',.24,.08),('pixel',.8,.08)]
        if mode=='range':configs += [('pixel',.35,.015),('pixel',.7,.015)]
        if mode in ('aux','combined'):
            configs += [('local',.50,.025),('polygon',.50,.025)]
        if mode in ('slim','lite','up','post','reliable','strict','qcurve','sure','partial','strong'):
            configs=[('raw',.2,.05),('raw',.85,.05)]
            side=max(box[2]-box[0],box[3]-box[1])
            if mode=='post':configs += [('polyblend',.20,.012),('polyblend',.85,.012)]
            if mode=='strict':configs=[('raw',.2,.02),('raw',.85,.02)]
            if mode=='strong':configs=[('raw',.2,.1),('raw',.85,.1)]
            if mode=='partial':configs=[('raw',.25,.05),('raw',.8,.05)]
            if mode=='sure':configs += [('local',.5,.007),('polygon',.5,.007)]
            if mode=='qcurve':
                configs += [('raw',.1,.014),('raw',.95,.014)]
        if mode in ('cross','tilt','symmetric','combined','lite','up','post','reliable','strict','qcurve','sure','partial','strong') or (mode=='slim' and side<50):
            gap=.5 if mode!='symmetric' else .8
            for j,(dx,dy) in enumerate([(gap,0),(-gap,0),(0,gap),(0,-gap)]):
                key='shift'+str((dx,dy))
                if key not in maps:
                    mats=np.array([[1,0,dx],[0,1,dy]],'f')
                    maps[key]=cv2.warpAffine(z,mats,z.shape[::-1])
                mul={'lite':.004,'tilt':.045,'up':.025}.get(mode,.014)
                if mode=='reliable':mul*=float(np.clip((certainty('raw')-.45)/.4,.1,1.0))
                configs.append((key,.5,mul))
        if mode in ('edge','shape'):
            for j,kernel in enumerate([(1,3),(3,1)]):
                for op in (0,1):
                    key='axis'+str((j,op))
                    if key not in maps:
                        maps[key]=(cv2.dilate if op else cv2.erode)(z,np.ones(kernel,'u1')) if mode=='edge' else z
                    if mode=='shape':
                        key='softaxis'+str((j,op))
                        maps[key]=.5*z+.5*(cv2.dilate if op else cv2.erode)(z,np.ones(kernel,'u1'))
                    configs.append((key,.55,.013))
        extras[mode]=[(encode(key,t),factor) for key,t,factor in configs]
        return extras[mode]
    output={}
    for name in names:
        field,qpower,cpower,t,mode=CONFIG[name]
        rle=encode(field,t)
        if rle is None:continue
        qval={'first':q[0,i],'last':q[2,i]}.get(field,quality)
        certainty_key=field if field in ('first','last','wrong') else 'raw'
        score=min(1.,float(box[4]*qval**qpower*certainty(certainty_key)**cpower))
        if name.startswith('q_'):
            r=RANK[name[2:]]
            d=box[4];u=certainty('raw')
            sv=max(box[2]-box[0],box[3]-box[1])
            if r==0:score=d**.5*quality**.5*u**2
            if r==1:score=d**1.3*quality**.5*u**2
            if r==2:score=d*quality**1.3*u**2
            if r==3:score=min(1,d/.86)*quality**.5*u**2
            if r==4:score=d*quality**.5*u**4
            if r==5:score*=.97 if sv<30 else 1.
            if r==6:score*=min(1.,d/.8)**.5
            if r==7:score*=min(1.,40/max(1.,sv))**.16
            if r==8:score=min(1,d/.65)*quality**.5*u**2
            if r==9:score=d*quality**.5*(.04/(1.04-u))**.5
            if r==10:score=d*quality**.5*u**1.5
            if r==11:score=score*(1.-min(.3,float(np.std(q[:,i]))))
            if r==12:score=d*quality**.1*u**2
            if r==13:score=d*(.5+.5*d)*quality**.25*u**2
            if r==14:score=d*quality**.5*u**2*min(1.,(box[5]/6)**.1)
            score=min(1.,max(0.,float(score)))
        alts=alternatives(mode) if score>=.05 else []
        output[name]=(score,rle,alts)
    return output

def one(task):
    iid,start,boxes=task
    rows=[prepare(i,box) for i,box in enumerate(boxes,start)]
    output={}
    for name in names:
        ordered=sorted((r[name] for r in rows if name in r),key=lambda d:-d[0])
        keep=[];main=[];other=[]
        for score,rle,alts in ordered:
            if keep and mask.iou([rle],keep,[0]*len(keep)).max()>.6:continue
            keep.append(rle)
            main.append((score,rle))
            seen={rle['counts']}
            for m,weight in alts:
                if m is not None and m['counts'] not in seen:
                    other.append((score*weight,m))
                    seen.add(m['counts'])
            if len(keep)==100:break
        merged=sorted(main+other,key=lambda d:-d[0])[:100]
        coco=[dict(image_id=iid,category_id=1,score=s,segmentation=r) for s,r in merged]
        output[name]=dict(image_id=iid,coco=coco)
    return output

def run(a):
    header=read(a.folder/'proposals.json')
    props=header['boxes']
    pin=digest(a.folder/'proposals.json')
    keys=a.names
    assert all(k in CONFIG for k in keys) and len(keys)==len(set(keys))
    for net in ['0','1','2','pixel']+(['local'] if any(k in LOCAL for k in keys) else []):
        info=read(a.folder/(net+'.json'))
        assert info['proposal']==pin and info['result']==digest(a.folder/(net+'.npy'))
        assert info['geometry']==digest(a.folder/('geometry.npy' if net in '012' else 'native.npy'))
        assert info['qualities']==digest(a.folder/(net+'_q.npy'))
    items=[]
    index=0
    for i,boxes in props.items():
        items.append((int(i),index,boxes))
        index+=len(boxes)
    assert index==header['meta']['detections']
    a.out.mkdir()
    with ExitStack() as stack:
        dest={k:stack.enter_context((a.out/(k+'.jsonl')).open('x',encoding='utf8')) for k in keys}
        pool=stack.enter_context(ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.folder,keys)))
        for i,result in enumerate(pool.map(one,items,chunksize=3),1):
            for k,row in result.items():
                dest[k].write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            if i%200==0:print(i,flush=True)
    save(a.out/'receipt.json',dict(meta=header['meta'],proposal=pin,source=digest(Path(__file__)),
          results={k:dict(config=CONFIG[k],sha256=digest(a.out/(k+'.jsonl'))) for k in keys}))
    print('completed',len(keys),len(items))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('folder','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--names',nargs='+',required=True)
    p.add_argument('--workers',type=int,default=5)
    run(p.parse_args())
