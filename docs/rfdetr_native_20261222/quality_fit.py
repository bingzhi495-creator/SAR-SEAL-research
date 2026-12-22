"""FIT-only conditional mask quality regression on completed 80x80 native caches.
No detector update or TEST inputs. Reads only the contiguous CPU float layout
produced by native_cache.py and checks each archive against the cache receipt.
"""
import argparse
import io
import pickle
import json
import sys
import zipfile
import collections
from hashlib import sha256
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor


def tensor(storage,offset,size,stride,grad,hooks):
    n,c,h,w=size
    if (offset,tuple(stride),grad,h,w)!=(0,(c*6400,6400,80,1),False,80,80):
        raise ValueError('Requires contiguous native crops')
    return tuple(size)


class Metadata(pickle.Unpickler):
    def find_class(self,mod,name):
        return {('torch._utils','_rebuild_tensor_v2'):tensor,('torch','FloatStorage'):'f32',
                ('collections','OrderedDict'):collections.OrderedDict}[mod,name]

    def persistent_load(self,item):
        if tuple(item[:4])!=('storage','f32','0','cpu'):
            raise ValueError('Unexpected storage')
        return item[4]


def read(p):
    return json.loads(p.read_bytes())


def chunks(path,split,view,seed):
    info=read(path/'cache.json')
    assert info['split']==split and info['seed']==int(seed) and info['view']==view
    assert info['images']==(2937 if split=='fit' else 705)
    total=0
    for name,entry in info['files'].items():
        f=path/name
        assert sha256(f.read_bytes()).hexdigest()==entry['sha256']
        with zipfile.ZipFile(f) as archive:
            assert archive.read(f.stem+'/byteorder')==b'little'
            item=Metadata(io.BytesIO(archive.read(f.stem+'/data.pkl'))).load()
            rows=item['index']
            assert len(rows)==entry['count'] and item['inputs']==(len(rows),4 if split=='fit' else 3,80,80)
            x=np.frombuffer(archive.read(f.stem+'/data/0'),dtype='<f4').reshape(item['inputs'])
            for start in range(0,len(rows),64):
                yield x[start:start+64],rows[start:start+64]
            total+=len(rows)
    assert total==info['windows']


def features(x):
    z,c,g=x[:,0],x[:,1],x[:,2]
    m=z>0
    dim=(1,2)
    def count(a):
        return a.sum(axis=dim,dtype=np.float64)
    def avg(a,sel,n):
        return count(a*sel)/n
    area=count(m)
    assert min(area)>=16
    h=m.any(axis=2).sum(axis=1)
    w=m.any(axis=1).sum(axis=1)
    pos=np.arange(80,dtype='f')
    px=(m.sum(axis=1)@pos)/area
    py=(m.sum(axis=2)@pos)/area
    dx=pos[None,:]-px.astype('f')[:,None]
    dy=pos[None,:]-py.astype('f')[:,None]
    a=avg(dx[:,None,:]**2,m,area)
    b=avg(dy[:,:,None]**2,m,area)
    ab=avg(dy[:,:,None]*dx[:,None,:],m,area)
    skew=np.sqrt((a-b)**2+4*ab**2)/(a+b+.01)
    pad=np.pad(m,((0,0),(1,1),(1,1)),mode='edge')
    vec=[pad[:,i:i+80,j:j+80] for i,j in ((1,0),(1,2),(0,1),(2,1))]
    inside=m&~(vec[0]&vec[1]&vec[2]&vec[3])
    outside=(~m)&(vec[0]|vec[1]|vec[2]|vec[3])
    edge=inside|outside
    feat=[area,np.minimum(w,h),np.maximum(w,h),area/(w*h),skew,
          count(inside)/area,count(outside)/area,(a+b)/area]
    coarse=c>0
    feat.extend([count(coarse&m)/np.maximum(1,count(coarse|m)),
                 count((z>.5)&m)/area,count(z>-.5)/area,count(z>2)/area,
                 count(z>4)/area,z.max(axis=dim),c.max(axis=dim)])
    vals=[g,np.log1p(8*g),z,c,z-.25-c,np.abs(z)]
    for sel in (m,inside,outside,edge):
        n=np.maximum(1,count(sel))
        for val in vals:
            u=avg(val,sel,n)
            feat.extend([u,np.sqrt(np.maximum(0,avg(val*val,sel,n)-u*u))])
    return np.stack(feat,axis=1)


def load(path,split,view,seed):
    arrays,loc,y=[],[],[]
    for data,ids in chunks(path/seed/view/split,split,view,seed):
        arrays.append(features(data))
        loc.extend(ids)
        if split=='fit':
            fg=data[:,0]>0
            gt=data[:,3]>.5
            y.extend((fg & gt).sum((1,2))/(fg|gt).sum((1,2)))
    feat=np.concatenate(arrays)
    assert np.isfinite(feat).all() and len(feat)==len(loc)
    return feat,loc,np.array(y)


def run(a):
    a.out.mkdir()
    report=dict(split='FIT2937 to DEV705',sklearn=sklearn.__version__,numpy=np.__version__,seeds={})
    for seed in ('5202','5203'):
        x,_,y=load(a.dest,'fit','id',seed)
        assert len(x)==len(y)=={'5202':7364,'5203':7479}[seed] and np.isfinite(y).all()
        models=[]
        for n in [8,x.shape[1]]:
            model=HistGradientBoostingRegressor(max_iter=120,learning_rate=.06,max_leaf_nodes=15,
                    max_bins=127,min_samples_leaf=36,l2_regularization=1.,random_state=5250,early_stopping=False)
            model.fit(x[:,:n],y)
            models.append((n,model))
        info=dict(samples=len(x),target_iou_mean=float(y.mean()),dimensions=[n for n,m in models],views={})
        report['seeds'][seed]=info
        print('trained',seed,info,flush=True)
        for view in ['id','h','v','u']:
            f,loc,_=load(a.dest,'dev',view,seed)
            scores=np.stack([m.predict(f[:,:n]) for n,m in models],1)
            assert np.isfinite(scores).all()
            file=a.out/(seed+'_'+view+'.json')
            rows=[[i,r,*pair.tolist()] for (i,r,_,_),pair in zip(loc,scores)]
            assert len(set((i,r) for i,r,_,_ in rows))==len(rows)
            with file.open('x',encoding='utf-8') as stream:
                json.dump(rows,stream,allow_nan=False)
            info['views'][view]=dict(windows=len(rows),sha256=sha256(file.read_bytes()).hexdigest(),
                quantiles=np.quantile(scores,[.1,.5,.9],axis=0).tolist())
            print(seed,view,len(rows),flush=True)
    with (a.out/'summary.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,allow_nan=False,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dest','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
