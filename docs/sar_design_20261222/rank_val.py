"""Can mask geometry and local SAR statistics improve ranking alone? VAL only."""
from pathlib import Path
import argparse,sys,time,json,pickle
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import cv2
import numpy as np
from pycocotools import mask
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from crops import roster,digest,read,save,Archive,NAMES
from decide import contour
cv2.setNumThreads(1)
SEED=7971
POWERS=(0,1,2,4,8,16)
KERNEL=np.ones((3,3),np.uint8)

def features(gray,m):
    """Extract statistics in image pixels, including two exterior rings and inner edges."""
    binary=np.asarray(m,dtype='uint8')
    x,y,w,h=cv2.boundingRect(binary)
    assert w and h
    area=cv2.countNonZero(binary)
    left,top=max(x-5,0),max(y-5,0)
    region=np.s_[top:y+h+5,left:x+w+5]
    z=gray[region].astype('f')/255.
    b=binary[region]
    t=cv2.moments(b,binaryImage=True)
    cx,cy=t['m10']/area,t['m01']/area
    dx,dy,xy=t['mu20']/area,t['mu02']/area,t['mu11']/area
    delta=np.hypot(dx-dy,2*xy)
    radius=np.sqrt(dx+dy+1.)
    major=dx+dy+delta
    minor=max(0.,dx+dy-delta)
    inner=cv2.erode(b,KERNEL)
    outer=cv2.dilate(b,KERNEL)
    wide=cv2.dilate(outer,KERNEL,iterations=3)
    diff=z-cv2.blur(z,(5,5))
    edge=cv2.dilate(z,KERNEL)-cv2.erode(z,KERNEL)
    cc=cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    perimeter=sum(cv2.arcLength(c,True) for c in cc)
    hu=cv2.HuMoments(t).flatten()
    out=[np.log(area),min(w,h),max(w,h),area/(w*h),min(w,h)/max(w,h),
         abs((cx+left-x+.5)/w-.5)+abs((cy+top-y+.5)/h-.5),
         radius,(minor+1.)/(major+1.),abs(xy)/(dx+dy+.01),
         len(cc),perimeter/np.sqrt(area),inner.sum()/area,outer.sum()/area,
         *np.log1p(np.abs(hu)*10000.)]
    means=[]
    for sample in (b,inner,b-inner,outer-b,wide-outer):
        idx=sample>0
        if np.any(idx):
            v=z[idx]
            d=diff[idx]
            row=[v.mean(),v.std(),v.max(),v.min(),d.mean(),d.std(),edge[idx].mean()]
        else:row=[0.]*7
        means.append(row[0])
        out.extend(row)
    out.extend([means[0]-means[4],means[2]-means[3],means[1]-means[2],
                (means[2]+.04)/(means[3]+.04)])
    return out

def train_chunk(item):
    w,name,h1,h2=item
    f=w/'native'/name
    p=w/'polish'/(f.stem+'.npy')
    assert digest(f)==h1 and digest(p)==h2
    with np.load(f) as z:patches=z['native']
    fields=np.load(p,allow_pickle=False)
    assert len(patches)==len(fields)
    xs=[];ys=[]
    for (gray,gt,_),(area,_,vertex) in zip(patches,fields):
        a=area/255.
        v=vertex/255.
        vb=contour(v>.5)
        broad=.4*a+.2*vb+.4*contour(v>.42)
        seen=set()
        for m in (broad>.5,a>.5,a>.2,a>.82,vb>.5):
            pin=np.packbits(m).tobytes()
            if not m.any() or pin in seen:continue
            seen.add(pin)
            iou=(m & gt).sum()/(m|gt).sum()
            target=np.mean(iou>=np.linspace(.50,.95,10))
            xs.append(features(gray,m));ys.append(target)
    return np.asarray(xs,'f'),np.asarray(ys,'f')

def run(a):
    begin=time.perf_counter()
    out=a.work/'rank_val'
    out.mkdir()
    ds=read(a.work/'native/index.json')
    fields=read(a.work/'polish/index.json')
    assert ds['kept']==8901 and ds['train']==NAMES['train']
    assert fields['cache']==digest(a.work/'native/index.json')
    jobs=[(a.work,k,v,fields['chunks'][k]) for k,v in ds['bins'].items()]
    with ProcessPoolExecutor(3) as pool:
        parts=list(pool.map(train_chunk,jobs))
    x,y=(np.concatenate(v)for v in zip(*parts))
    assert np.isfinite(x).all() and len(x)==len(y)
    reg=HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,learning_rate=.075,
          min_samples_leaf=48,l2_regularization=3.,early_stopping=False,random_state=SEED)
    print('training',x.shape,time.perf_counter()-begin,flush=True)
    reg.fit(x,y)
    path=a.work/'rank_train_PRIVATE.pkl'
    with path.open('xb')as f:pickle.dump(reg,f)
    trained=time.perf_counter()
    print('trained',trained-begin,flush=True)
    split='val'
    files=roster(a.root,a.work,split)
    ref=a.work/'scale_detail/main_quality.jsonl'
    val=read(HERE/'results/scale_detail.json')['results']['main_quality']
    assert val['sha256']==digest(ref)
    db=Archive(a.root)
    ys=[];rows=[]
    with ref.open('rb') as f:
        for line in f:
            t=json.loads(line)
            gray=db.image(files[t['image_id']])
            for ob in t['coco']:
                ys.append(features(gray,mask.decode(ob['segmentation'])))
            rows.append(t)
    assert [t['image_id'] for t in rows]==list(files) and len(ys)==val['detections']
    db.close()
    confidence=np.clip(reg.predict(np.asarray(ys,'f')),.10,.99)
    i=0
    with ExitStack()as stack:
        sinks={p:stack.enter_context((out/('q%d.jsonl'%p)).open('x',encoding='utf8')) for p in POWERS}
        for t in rows:
            src=t['coco']
            q=confidence[i:i+len(src)]
            i+=len(src)
            def keys(records):return Counter((z['image_id'],z['category_id'],tuple(z['segmentation']['size']),z['segmentation']['counts'])for z in records)
            refset=keys(src)
            for power,sink in sinks.items():
                ordered=[dict(z,score=z['score']*float(c)**power)for z,c in zip(src,q)]
                ordered.sort(key=lambda z:-z['score'])
                assert keys(ordered)==refset and len(ordered)<=100
                if power==0:assert ordered==src
                sink.write(json.dumps(dict(t,coco=ordered),allow_nan=False,separators=(',',':'))+'\n')
    assert i==len(confidence) and digest(ref)==val['sha256']
    checks={p:digest(out/('q%d.jsonl'%p))for p in POWERS}
    assert checks[0]==val['sha256']
    report=dict(source=digest(Path(__file__)),seed=SEED,model=digest(path),sklearn=sklearn.__version__,
                training_split='train',windows=8901,examples=len(x),features=x.shape[1],train_seconds=trained-begin,
                val_seconds=time.perf_counter()-trained,split=split,images=len(files),detections=i,
                identical_mask_multiset_per_image=True,reference=val['sha256'],predictions=checks,
                preregistered_diagnostic='q4',powers=POWERS)
    save(a.out,report)
    print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
