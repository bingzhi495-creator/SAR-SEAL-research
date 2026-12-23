"""Post-hoc sensitivity study. Domain development masks choose the direction and radius."""
from pathlib import Path
import sys,argparse,time
import numpy as np,cv2
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from external_test import data,gt_table,instance,diagnostics,groups
from assess import read,save,digest,dataset,evaluate,predictions,weights

def morph(rle,mode,sign):
    if mode=='none' or max(mu.toBbox(rle)[2:])<16:return rle
    raw=mu.decode(rle);h,w=raw.shape
    x,y,b,d=mu.toBbox(rle).astype(int)
    u,v=max(0,x-3),max(0,y-3)
    area=raw[v:y+d+3,u:x+b+3]
    if mode=='soft':
        g=cv2.GaussianBlur(area.astype('f'),(3,3),0,borderType=cv2.BORDER_CONSTANT)
        result=g>=.25 if sign>0 else g>.75
    else:
        assert mode in ('cross','square')
        k=cv2.getStructuringElement(cv2.MORPH_CROSS if mode=='cross' else cv2.MORPH_RECT,(3,3))
        result=(cv2.dilate if sign>0 else cv2.erode)(area,k,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    if not result.any():return rle
    area[:]=result
    out=mu.encode(np.asfortranarray(raw))
    out['counts']=out['counts'].decode('ascii')
    return out

def apply(d,c):
    if c['mode']=='none':return d
    return {i:[dict(r,segmentation=morph(r['segmentation'],c['mode'],c['sign'])) for r in rows] for i,rows in d.items()}

def bias(gt,d):
    ratios=[]
    for i,g in gt.items():
        p,m,_,_=instance(g,d[i])
        for j,k in m.items():ratios.append(float(mu.area(p[j]))/float(mu.area(g[k])))
    return dict(n=len(ratios),mean=np.mean(ratios),median=np.median(ratios))

def fit(a):
    domain=a.domain
    db,pin=dataset(a.local,domain,'dev')
    gt=gt_table(db)
    prev=read(HERE/'results'/('lock_'+domain+'.json'))
    out={}
    for profile in ('native','pair'):
        path=a.local/('dev_'+domain+'_'+profile)
        proposal=prev['selection'][profile]
        assert not proposal['combine']
        z={k:d for k,_,d in predictions(path,db)}
        options={}
        for start,key in [('base','unit_cal'),('adapt',proposal['selected'])]:
            r=bias(gt,z[key]);sign=1 if r['median']<1 else -1
            for mode in ('none','soft','cross','square'):
                c=dict(start=profile+'_'+start,key=key,mode=mode,sign=sign,bias=r)
                stats,_=evaluate(db,apply(z[key],c))
                c['metrics']=stats
                options[start+'_'+mode]=c
        best=max(options,key=lambda s:options[s]['metrics']['AP'])
        print(domain,profile,best,[(k,round(v['metrics']['AP'],2)) for k,v in options.items()],flush=True)
        out[profile]=dict(options=options,selected=best)
    save(a.out,dict(source=digest(Path(__file__)),plan=digest(HERE/'REFINEMENT.md'),domain=domain,dev=pin,profiles=out))

def select(profile,spec):
    return spec['profiles'][profile]['options'][spec['profiles'][profile]['selected']]

def test(a):
    spec=read(a.fit)
    assert digest(a.fit)==a.pin and spec['source']==digest(Path(__file__)) and spec['domain']==a.domain
    db,pin,_,rows=data(a.local,a.domain)
    tables=groups(a.local/a.domain,a.domain,db)
    sums=read(HERE/'results'/('test_'+a.domain+'.json'))
    boot=weights(db,1500)
    report={}
    for profile in ('native','pair'):
        c=select(profile,spec)
        out=apply(rows[c['start']],c)
        stats,x=evaluate(db,out,boot)
        compare={}
        for t in [profile+'_base',profile+'_adapt','cat']:
            obs,y=evaluate(db,rows[t],boot)
            assert abs(obs['AP']-sums['systems'][t]['metrics']['AP'])<1e-9
            z=x-y
            compare[t]=dict(delta=z[0],low=np.quantile(z[1:],.025),high=np.quantile(z[1:],.975))
        sensitive={}
        for k,d in [('revised',out),('start',rows[c['start']])]:
            sensitive[k]=evaluate(db,{i:[r for r in p if r['score']>=.1] for i,p in d.items()})[0]['AP']
        report[profile]=dict(config=c,metrics=stats,paired=compare,errors=diagnostics(db,out,stats),sensitivity=sensitive,
             subgroup={k:evaluate(t,out)[0] for k,t in tables.items()})
        print(profile,c['mode'],stats['AP'],stats['FP'],stats['FN'],compare[profile+'_base'],flush=True)
    save(a.out,dict(domain=a.domain,data=pin,selection=a.pin,source=digest(Path(__file__)),systems=report))

if __name__=='__main__':
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    for k in ('local','out','fit'):p.add_argument('--'+k,required=k!='fit',type=Path)
    p.add_argument('--domain',required=True);p.add_argument('--pin')
    args=p.parse_args()
    if args.fit:test(args)
    else:fit(args)
