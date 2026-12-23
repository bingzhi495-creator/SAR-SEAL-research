"""Extract fixed, label-free evidence for each native candidate. Only train reads target boxes."""
import sys,argparse,time
from pathlib import Path
import numpy as np,cv2
HERE=Path(__file__).resolve().parent
DOCS=HERE.parent
sys.path.insert(0,str(DOCS/'rfdetr_prompt_20261222'))
from data import Archive,digest,read,save,NAMES,roster,TRAIN
PINS=dict(train='8754f62f67a132bec51c6e4ebebceab5e699792f7ded42b2de0b5f0cc4b7264e',
          val='3e70bf03235e4a24121eeda5b695bda185cf7f6104df29476fff64dc5c9c50d0',
          test='a77290b72fa31b4be8c5749fe6dfd03a4341c23ddd9b90c911ee2e5fe7eba7a8')
K=6
SIDE=32
def iou(box,other):
    lo=np.maximum(box[:,None,:2],other[None,:,:2])
    hi=np.minimum(box[:,None,2:4],other[None,:,2:4])
    inter=(hi-lo).clip(0).prod(2)
    area=lambda t:(t[:,2:4]-t[:,:2]).prod(1)
    return inter/(area(box)[:,None]+area(other)[None,:]-inter).clip(.001)

def features(gray,boxes):
    w=(boxes[:,2:4]-boxes[:,:2]).clip(2)
    c=(boxes[:,2:4]+boxes[:,:2])*.5
    # One axis-aligned query aligned to the physical width and height of the proposal.
    axis=((np.arange(SIDE,dtype='f')+.5)/SIDE-.5)*2.8
    coords=c[:,None,:]-.5+axis[None,:,None]*w[:,None,:]
    x=np.broadcast_to(coords[:,None,:,0],(len(w),SIDE,SIDE))
    y=np.broadcast_to(coords[:,:,None,1],x.shape)
    img=cv2.remap(gray,x.reshape(-1,SIDE).copy(),y.reshape(-1,SIDE).copy(),cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT_101).reshape(x.shape)
    sc=boxes[:,4].clip(.001,.999)
    g=np.c_[np.log(w/28),np.log(sc/(1-sc))/3]
    delta=(c[None,:,:]-c[:,None,:])/w[:,None,:]
    dist=np.linalg.norm(delta,axis=2)
    ix=np.argsort(dist+np.eye(len(w))*1e6,axis=1,kind='stable')[:,:K]
    src=np.arange(len(w))[:,None]
    j=np.hstack([ix,np.tile(src,(1,K-ix.shape[1]))])
    rel=np.concatenate([np.abs(delta[src,j]).clip(max=4),np.log(w[j]/w[:,None]),
        iou(boxes,boxes)[src,j,None],(sc[j]-sc[:,None])[:,:,None]],axis=-1)
    valid=(j!=src)&(dist[src,j]<4.)
    return img,g.astype('f'),j,rel.astype('f'),valid

def main(a):
    cv2.setNumThreads(1)
    assert __debug__ and not a.out.exists() and digest(a.boxes)==PINS[a.split]
    cfg=read(a.boxes)
    files=roster(a.root,a.work,a.split,a.manifest)
    assert cfg['meta']['roster']==NAMES[a.split] and set(map(str,files))==set(cfg['data'])
    gt={}
    if a.split=='train':
        assert cfg['meta']['detector']=='d_base_8201'
        assert cfg['meta']['source']==digest(HERE/'training_candidates.py')
        assert digest(a.root/'annotations/train2017.json')==TRAIN
        for t in read(a.root/'annotations/train2017.json')['annotations']:
            if t['image_id'] in files:
                x,y,w,h=t['bbox']
                gt.setdefault(t['image_id'],[]).append([x,y,x+w,y+h])
        assert sum(map(len,gt.values()))==9135
    else:
        assert not cfg['meta']['oracle'] and cfg['meta']['grid']==['mask','mask']
    d=Archive(a.root)
    arrays=[];n=0
    try:
        for iid,b in cfg['data'].items():
            if not b:continue
            box=np.asarray(b,dtype='f')
            if a.split=='train':box[:,2:4]=(box[:,2:4]+1).clip(0,800)
            pix,g,j,rel,valid=features(d.image(files[int(iid)]),box)
            target=np.zeros(len(box),'f')
            if gt.get(int(iid)):
                overlap=iou(box,np.asarray(gt[int(iid)],dtype='f')).max(1)
                target=np.clip((overlap-.40)/.50,0,1)
            arrays.append((pix,g,j+n,rel,valid,target))
            n+=len(b)
    finally:d.close()
    x=list(map(np.concatenate,zip(*arrays)))
    assert all(np.isfinite(v).all() for v in x)
    assert n==sum(map(len,cfg['data'].values()))
    if a.split!='train':assert not x[-1].any()
    with a.out.open('xb') as f:np.savez(f,**dict(zip(['image','geom','neighbors','relation','valid','target'],x)))
    rec=dict(sha256=digest(a.out),n=n,split=a.split,source=digest(Path(__file__)),proposal=digest(a.boxes),
             positive=int((x[-1]>.2).sum()) if gt else None,images=len(files))
    save(a.out.with_suffix('.meta.json'),rec)
    print('VERIFIED',rec,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','out','boxes'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--split',choices=list(PINS),required=True)
    main(p.parse_args())
