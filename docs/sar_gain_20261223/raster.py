"""Run label-free prompt and native stages on a sealed, non-oracle box set."""
import argparse,sys,time
from pathlib import Path
import numpy as np
import cv2,torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import project,shore
from project import ship,phase,fields,digest,read,save,Archive,NAMES,roster
import boundary

@torch.inference_mode()
def generate(a):
    box=a.folder/'boxes.json'
    rec=read(box)
    m=rec['meta']
    assert not m['oracle'] and m['split']==a.split and m['roster']==NAMES[a.split]
    files=roster(a.root,a.work,a.split,a.manifest)
    assert list(map(str,files))==list(rec['data']) and m['images']==len(files)
    n=m['boxes']
    assert 0<n==sum(map(len,rec['data'].values()))<=100*len(files)
    assert len(set(a.heads))==len(a.heads) and len(set(a.edges))==len(a.edges)
    nets=[];weights={};edge=[];pins={}
    for name in a.heads:
        path=(a.night if name.startswith('m_') else a.bank)/name
        model=ship.load(a,name) if name.startswith('m_') else project.load(a,path)
        nets.append(model.to('cuda',memory_format=torch.channels_last).eval())
        weights[name]=digest(path/'ema.pt')
    for name in a.edges:
        path=(a.night if name.startswith('b_') else a.bank)/name
        model=(boundary if name.startswith('b_') else shore).load(path)
        edge.append(model.to('cuda',memory_format=torch.channels_last).eval())
        pins[name]=digest(path/'ema.pt')
    out=a.folder/'main'; raw=a.folder/'main_native'
    out.mkdir();raw.mkdir()
    p=np.lib.format.open_memmap(out/'p.npy',mode='w+',shape=(n,2,160,160),dtype=np.float16)
    q=np.empty((n,11),'f');g=np.empty((n,3),'f')
    v=np.lib.format.open_memmap(raw/'x.npy',mode='w+',shape=(n,2,128,128),dtype=np.float16)
    orig=np.empty((n,2),np.int64)
    db=Archive(a.root);start=time.perf_counter()
    i=0;items=[];patch=[]
    try:
        for iid,name in files.items():
            gray=db.image(name)
            boxes=rec['data'][str(iid)]
            for b,row in zip(boxes,fields.examples(gray,boxes,160,a.zoom)):
                origin=np.rint((np.asarray(b[:2])+b[2:4])*.5-64).astype(int)
                orig[i+len(items)]=origin
                patch.append(boundary.native(gray,origin));items.append(row)
                if len(items)==32 or i+len(items)==n:
                    batch=[fields.apply(net,items,160,a.tta) for net in nets]
                    j=i+len(items)
                    p[i:j]=np.mean([t[0] for t in batch],axis=0,dtype=np.float32)
                    q[i:j]=np.mean([t[1] for t in batch],axis=0,dtype=np.float32)
                    g[i:j]=batch[0][2]
                    buf=[]
                    for pos in range(i,j):
                        local=g[pos].copy()
                        local[:2]-=orig[pos]
                        buf.append((patch[pos-i],boundary.sample_fields(p[pos],local)))
                    pred=[boundary.predict(net,buf) for net in edge]
                    v[i:j]=np.mean(pred,axis=0,dtype=np.float32)
                    if j//1200!=i//1200:print(j,round(time.perf_counter()-start,2),flush=True)
                    i=j;items.clear();patch.clear()
    finally:
        db.close()
    assert i==n and not items and np.isfinite(q).all()
    p.flush();v.flush()
    del p,v
    np.save(out/'geometry.npy',g);np.save(out/'q.npy',q);np.save(raw/'origin.npy',orig)
    save(out/'fields.json',dict(source=digest(Path(__file__)),head=digest(Path(ship.__file__)),
        weights=weights,proposals=digest(box),meta=m,size=160,tta=a.tta,batch=32,zoom=a.zoom,
        cache={f:digest(out/f)for f in ('geometry.npy','q.npy','p.npy')}))
    save(raw/'native.json',dict(source=digest(Path(__file__)),weights=pins,images=len(files),
        boxes=n,fields=digest(out/'fields.json'),sha256=digest(raw/'x.npy'),origin=digest(raw/'origin.npy'),
        elapsed=time.perf_counter()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','bank','night','folder'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('heads','edges'):p.add_argument('--'+k,nargs='+',required=True)
    p.add_argument('--tta',type=int,default=4,choices=(4,8))
    p.add_argument('--zoom',type=float,default=.93)
    p.add_argument('--split',required=True,choices=('val','test'))
    p.add_argument('--manifest',type=Path)
    a=p.parse_args()
    if a.split=='test':
        raise SystemExit('Use the separate locked prediction driver for test')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.40)
    generate(a)
