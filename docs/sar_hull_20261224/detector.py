"""Targeted full-vessel crops, low-contrast targets and textured background mining."""
from pathlib import Path
import sys,argparse,collections
import numpy as np,cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_domain_train_20261223'))
import train_detector as td
from train_detector import save,digest,read,SIDE

def pools(data,root):
    meta=read(root/'train.json')
    ann=collections.defaultdict(list)
    for z in meta['annotations']:ann[z['image_id']].append(z)
    groups={'big':[],'long':[],'weak':[],'clutter':[]}
    scores=[];tiles=[]
    for i,(boxes,im) in enumerate(zip(data.box,meta['images'])):
        image=data.x[i]
        left=(800-im['width'])//2;top=(800-im['height'])//2
        if len(boxes)!=len(ann[im['id']]):
            from pycocotools import mask as mu
            ann[im['id']]=[t for t in ann[im['id']] if t['segmentation'] and
                mu.area(mu.merge(mu.frPyObjects(t['segmentation'],im['height'],im['width'])))>0]
        assert len(boxes)==len(ann[im['id']])
        for b,t in zip(boxes,ann[im['id']]):
            x,y,X,Y=map(int,b)
            if t['area']>=9216:groups['big'].append((i,b))
            if max(X-x,Y-y)>=110:groups['long'].append((i,b))
            # Relative bright return inside the native box vs. its local annulus.
            m=max(6,min(32,(X-x+Y-y)//4))
            l=max(left,x-m);r=min(800,X+m,800-left)
            u=max(top,y-m);v=min(800,Y+m,800-top)
            win=image[u:v,l:r];ring=np.ones(win.shape,bool)
            ring[y-u:Y-u,x-l:X-l]=False
            sea=win[ring]
            if sea.size:
                z=(np.percentile(image[y:Y,x:X],90)-np.median(sea))/(float(sea.std())+8)
                scores.append((z,i,b))
        # Search only inside real image pixels. Exclude all labelled boxes and margin.
        active=np.zeros_like(image)
        for x,y,X,Y in boxes.astype(int):
            active[max(0,y-6):Y+6,max(0,x-6):X+6]=1
        s=48
        for y in range(top,top+im['height']-s+1,s):
            for x in range(left,left+im['width']-s+1,s):
                if active[y:y+s,x:x+s].any():continue
                patch=image[y:y+s,x:x+s]
                tiles.append((float(patch.std()+.3*patch.mean()),i,(x,y,x+s,y+s)))
    scores.sort(key=lambda x:x[0])
    groups['weak']=[(i,b) for _,i,b in scores[:len(scores)//4]]
    tiles.sort(key=lambda x:-x[0])
    groups['clutter']=[(i,b) for _,i,b in tiles[:max(1,len(tiles)//10)]]
    return groups

def fit(a):
    ledger=collections.Counter()
    sizes={}
    original=td.TrainSampler
    class Sampler(original):
        def __init__(self,root,seed):
            super().__init__(root,seed)
            if a.mode=='regular':return
            self.bank=pools(self,root)
            sizes.update({k:len(v) for k,v in self.bank.items()})
            print('POOLS',sizes,flush=True)
        def crop(self):
            if a.mode=='regular':
                ledger['normal']+=1
                return super().crop()
            r=self.rng
            u=r.random()
            kind='normal'
            if a.mode=='large':
                if u<.23:kind='big'
                elif u<.4:kind='long'
                elif u<.6:kind='scene'
            elif a.mode=='view':
                if u<.60:kind='scene'
            else:
                if a.mode in ('weak','both') and u<.23:kind='weak'
                if a.mode in ('clutter','both') and .23<=u<.46:kind='clutter'
            ledger[kind]+=1
            if kind=='normal':return super().crop()
            if kind=='scene':
                i=int(r.integers(len(self.box)));x=y=0;side=800
            else:
                bank=self.bank[kind];assert bank,kind
                i,b=bank[r.integers(len(bank))]
                x0,y0,x1,y1=b
                if kind in ('big','long'):
                    side=int(r.choice([544,640,704,768,800]))
                    side=min(800,max(side,int(max(x1-x0,y1-y0)*1.25+1)))
                    side+=side%2
                else:side=int(r.choice([256,320,384,448]))
                def origin(lo,hi):
                    start=max(0,hi-side);stop=min(800-side,lo)
                    if start>stop:return int(np.clip((lo+hi-side)*.5,0,800-side))//2*2
                    return int(r.uniform(start,stop))//2*2
                x,y=origin(x0,x1),origin(y0,y1)
            patch=self.x[i,y:y+side,x:x+side]
            fg=self.y[i,y//2:(y+side)//2,x//2:(x+side)//2]
            b=(self.box[i]-np.array([x,y,x,y],'f')).clip(0,side)*(SIDE/side)
            b=b[np.min(b[:,2:]-b[:,:2],axis=1)>=2]
            patch=cv2.resize(patch,(SIDE,SIDE),interpolation=cv2.INTER_LINEAR)
            fg=cv2.resize(fg,(SIDE//2,SIDE//2),interpolation=cv2.INTER_LINEAR)
            flip=r.integers(8)
            if flip&1:
                patch,fg=patch[:,::-1],fg[:,::-1];b[:,[0,2]]=SIDE-b[:,[2,0]]
            if flip&2:
                patch,fg=patch[::-1],fg[::-1];b[:,[1,3]]=SIDE-b[:,[3,1]]
            if flip&4:
                patch,fg=patch.T,fg.T;b=b[:,[1,0,3,2]]
            return patch,fg,b
    td.TrainSampler=Sampler
    td.fit(a)
    rec=read(a.out/'train.json')
    save(a.out/'sampling.json',dict(mode=a.mode,source=digest(Path(__file__)),history=digest(a.out/'train.json'),
         weights=rec['sha256'],train=rec['train'],trace=dict(ledger),eligible=sizes))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dataset','night','out'):p.add_argument('--'+k,type=Path,required=True)
    for k,v in dict(seed=9201,steps=1600,batch=8).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--mode',choices=['large','regular','view','weak','clutter','both'],required=True)
    p.add_argument('--backbone-lr',type=float,default=3e-5)
    p.add_argument('--head-lr',type=float,default=2.5e-4)
    p.set_defaults(check=False)
    fit(p.parse_args())
