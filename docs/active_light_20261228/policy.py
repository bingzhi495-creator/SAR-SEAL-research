"""All fits use only Train OOF outputs. No input to decide() contains a future lamp."""
import numpy as np
import cv2
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from segment import PAIRS

SIZE=32
TILES=(512//SIZE)**2
LOOKUP=np.array([[PAIRS.index(tuple(sorted([a,(a+d)%4]))) for d in range(4)] for a in range(4)])
# First-frame anchors are physical light indices in clockwise array order.
# Flip y to use an image-grid convention. These are fixed chart axes, not measured on Test.
AXIS=np.array([[-.627596,.325765],[.326017,.627465],[.628043,-.324902],[-.327978,-.626443]])
AXIS[:,1]*=-1
AXIS/=np.linalg.norm(AXIS,axis=1,keepdims=True)

def histograms(pred,y):
    out=np.empty((len(y),len(PAIRS),2,256),np.int64)
    for i,(maps,gt) in enumerate(zip(pred,y)):
        for j,q in enumerate(maps):
            out[i,j,0]=np.bincount(q.ravel(),minlength=256)
            out[i,j,1]=np.bincount(q[gt],minlength=256)
    return out

def calibrate(hist,w):
    # One common segmentation threshold for all strategies. No threshold fit per lamp.
    count=hist.sum(-1)[:,0,1]
    pos=count>0
    pp,tp=np.moveaxis(hist[:,:,:,::-1].cumsum(-1)[:,:,:,::-1],2,0)
    dice=2*tp/(pp+count[:,None,None]).clip(1)
    valid=np.arange(26,231,13)
    dm=np.average(dice[pos].mean(1),axis=0,weights=w[pos])
    t=int(valid[dm[valid].argmax()])
    area=64
    if (~pos).any():
        opts=np.array([16,32,64,128,256,512,1024,2048,4096])
        det=pp[:,:,t,None]>=opts[None,None,:]
        def rate(ix):return np.average(det[ix].mean(1),axis=0,weights=w[ix])
        area=int(opts[(rate(pos)-rate(~pos)).argmax()])
    return t,area

def tile(a):
    return a.reshape(16,32,16,32).transpose(0,2,1,3).reshape(TILES,SIZE**2)

def contribution(gt,maps,threshold,area):
    """Exact additive decomposition of D(pair) - D(single), or a clean-area surrogate."""
    g=gt.sum()
    p=np.stack([tile(v>=threshold).sum(-1) for v in maps])
    if not g:
        q=-p/p.sum(1,keepdims=True).clip(area)
        return q[1:]-q[:1],q[1:],q[1:]
    tp=np.stack([tile((v>=threshold)&gt).sum(-1) for v in maps])
    den=p.sum(1)+g
    dice=2*tp.sum(1)/den
    delta=(2*(tp[1:]-tp[0])-dice[0]*(p[1:]-p[0]))/den[1:,None]
    np.testing.assert_allclose(delta.sum(1),dice[1:]-dice[0],atol=1e-7)
    # Same sum after action centering, different spatial allocation: TP-only control.
    direct=2*tp[1:]/den[1:,None]
    err=(2*tp[1:]-p[1:]-tile(gt).sum(1))/den[1:,None]
    return delta,direct,err

def features(im,prob,a):
    """Features: plain luminance, detector evidence, directional gradients in first-light axes."""
    z=np.sqrt(im.astype('f')/255)
    q=prob.astype('f')/255
    b=cv2.GaussianBlur(z,(9,9),1.6)
    gx=cv2.Sobel(b,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(b,cv2.CV_32F,0,1,ksize=3)
    u,v=AXIS[a]
    du=tile(gx*u+gy*v); dv=tile(gy*u-gx*v)
    energy=du**2+dv**2
    m=tile(z);p=tile(q)
    def avg(t):return t.mean(1)
    raw=[avg(m),m.std(1),m.min(1),m.max(1),avg(m>.97),avg(energy),
         avg(abs(tile(z-b))),avg(m<.08)]
    sem=[avg(p),p.max(1),p.std(1),avg(p>.5),avg(p*(1-p)),avg((p>.1)&(p<.9))]
    t1=avg(du**2-dv**2)/(avg(energy)+1e-6)
    t2=avg(2*du*dv)/(avg(energy)+1e-6)
    rr,cc=np.indices((16,16),dtype='f').reshape(2,-1)-7.5
    geo=[avg(du),avg(dv),t1,t2,avg(du**3),avg(dv**3),u*cc+v*rr,u*rr-v*cc]
    return np.stack(raw+sem+geo,1).astype('f')

def moments(f):
    return np.concatenate([f.mean(1),f.std(1),f.max(1)],1)

def summarize_train(z,pred,w):
    y=z['y']
    h=histograms(pred,y)
    t,area=calibrate(h,w)
    count=h.sum(-1)[:,0,1]
    pp,tp=np.moveaxis(h[:,:,:,t:].sum(-1),2,0)
    d=2*tp/(count[:,None]+pp).clip(1)
    # Lock fixed pairs by OOF positive Dice. FPR is an independent constraint at evaluation.
    pos=count>0
    val=np.average(d[pos],axis=0,weights=w[pos])
    return t,area,val

def training_rows(z,pred,w,t,area):
    f=[];g=[];direct=[];errors=[];weights=[]
    for i,(x,y,maps) in enumerate(zip(z['x'],z['y'],pred)):
        for a in range(4):
            k=LOOKUP[a]
            f.append(features(x[a],maps[k[0]],a))
            change,raw,err=contribution(y,maps[k],t,area)
            g.append(change.T)
            direct.append(raw.T)
            errors.append(err.T)
            weights.append(w[i])
    return np.stack(f),np.stack(g),np.stack(direct),np.stack(errors),np.array(weights)

def forest(feat,tgt,w,seed,leaf):
    return ExtraTreesRegressor(n_estimators=64,max_features=.7,max_depth=11,
            min_samples_leaf=leaf,n_jobs=3,random_state=seed).fit(feat,tgt,sample_weight=w)

def orientation(f):
    # Use foreground evidence as a soft weight, coherence low -> default direction.
    t=(f[:,:,16:18]*(f[:,:,8:9]+.001)).sum(1)/(f[:,:,8:9]+.001).sum(1)
    return np.where(np.linalg.norm(t,axis=1)<.08,4,
             np.floor((np.arctan2(t[:,1],t[:,0])+np.pi)*2/np.pi).astype(int)%4)

def fit_policy(z,op,w,seed):
    t,area,val=summarize_train(z,op,w)
    f,g,direct,errors,weight=training_rows(z,op,w,t,area)
    base=int(np.argmax(val[4:7]))
    default=np.zeros((5,3));default[:,base]=1
    for k in range(4):
        sel=orientation(f)==k
        if weight[sel].sum()>=5:
            default[k]=np.average(g[sel].sum(1),axis=0,weights=weight[sel])
    centered=g-g.mean(-1,keepdims=True)
    no_delta=direct-direct.mean(-1,keepdims=True)
    centered_error=errors-errors.mean(-1,keepdims=True)
    np.testing.assert_allclose(centered_error.sum(1),centered.sum(1),atol=1e-7)
    np.testing.assert_allclose(no_delta.sum(1),centered.sum(1),atol=1e-7)
    flat_w=np.repeat(weight,TILES)
    models={}
    # Same number of trees and maximum depth in all blockwise fits.
    for tag,X,Y in [('local',f,centered),('no_axis',f[:,:,np.r_[0:14,20:22]],centered),
                    ('direct',f,no_delta),('fpfn',f,centered_error),
                    ('no_mask',np.concatenate([f[:,:,:8],f[:,:,14:]],2),centered),
                    ('unpaired',f,g)]:
        models[tag]=forest(X.reshape(-1,X.shape[-1]),Y.reshape(-1,3),flat_w,seed,24)
    models['whole']=forest(moments(f),centered.sum(1),weight,seed,4)
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=25.))
    ridge.fit(moments(f[:,:,:8]),g.sum(1),standardscaler__sample_weight=weight,
              ridge__sample_weight=weight)
    return dict(t=t,area=area,val=val,default=default,models=models,ridge=ridge)

def decide(first_image, first_map, policy):
    # This is the entire policy interface. It never accepts labels, object IDs or second shots.
    assert first_image.ndim==first_map.ndim==3
    f=np.stack([features(x,p,0) for x,p in zip(first_image,first_map)])
    models=policy['models']
    val=policy['val']
    score={}
    score['orientation']=policy['default'][orientation(f)]
    score['ridge']=policy['ridge'].predict(moments(f[:,:,:8]))
    score['whole']=models['whole'].predict(moments(f))
    for tag,X in [('local',f),('no_axis',f[:,:,np.r_[0:14,20:22]]),('direct',f),('unpaired',f),
                  ('fpfn',f),('no_mask',np.concatenate([f[:,:,:8],f[:,:,14:]],2))]:
        score[tag]=models[tag].predict(X.reshape(-1,X.shape[-1])).reshape(len(f),TILES,3).sum(1)
    chosen={k:4+v.argmax(1) for k,v in score.items()}
    chosen['fixed']=np.full(len(f),4+val[4:7].argmax())
    chosen['free_pair']=np.full(len(f),4+val[4:].argmax())
    chosen['free_single']=np.full(len(f),val[:4].argmax())
    chosen['first']=np.zeros(len(f),int)
    # Additional scheduling experiment. Estimated average raw gain plus centered preference.
    priority=score['unpaired'].mean(1)+score['local'].max(1)
    uncertainty=f[:,:,12].mean(1)
    return chosen,priority,uncertainty
