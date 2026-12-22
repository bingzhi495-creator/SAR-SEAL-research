"""Run the self-trained dual-grid head on frozen, label-free detections.
The validation-only known-box diagnostic is always marked as such.
"""
import argparse,sys,time
from pathlib import Path
import numpy as np
import torch
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase import features,newnet
from crops import read,save,digest,roster,Archive,NAMES,rect,extract

def examples(gray,boxes,n,zoom):
    for box in boxes:
        x,y,X,Y=box[:4]
        b=(x,y,X-x,Y-y)
        g=rect(b)
        g[:2]+=.5*g[2]*(1-zoom)
        g[2]*=zoom
        yield extract(gray,g,n),np.asarray(b[2:],np.float32),g

@torch.inference_mode()
def apply(net,items,n,tta):
    raw,wh,geo=map(np.stack,zip(*items))
    x=torch.from_numpy(raw).cuda().float().unsqueeze(1)/255.
    wh=torch.from_numpy(wh).cuda()
    side=torch.from_numpy(geo[:,2].copy()).cuda()
    z=features(x,torch.zeros_like(wh),wh,side,n)
    probs=[];quality=[]
    for i in range(tta):
        t=z if i<4 else z.flip(3)
        t=t.rot90(i%4,(2,3))
        if i&1:t=t[:,[0,1,3,2,4]]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y,q=net(t.contiguous(memory_format=torch.channels_last))
        y=y.sigmoid().rot90(-i%4,(2,3))
        probs.append(y if i<4 else y.flip(3))
        quality.append(q.sigmoid())
    p=torch.stack(probs).mean(0).half().cpu().numpy()
    q=torch.stack(quality).mean(0).cpu().numpy()
    assert np.isfinite(p).all() and np.isfinite(q).all()
    return p,q,geo

def run(a):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.22)
    cv2.setNumThreads(1)
    source=a.folder/'boxes.json'
    rec=read(source)
    meta=rec['meta']
    assert not meta['oracle'] or meta['split']=='val'
    files=roster(a.root,a.work,meta['split'],a.manifest)
    assert [str(k)for k in files]==list(rec['data']) and len(files)==meta['images']
    net=newnet(a.work,a.tag).to('cuda',memory_format=torch.channels_last)
    db=Archive(a.root)
    count=meta['boxes']
    n=a.size
    out=a.folder/a.out
    out.mkdir()
    pred=np.lib.format.open_memmap(out/'p.npy',mode='w+',shape=(count,2,n,n),dtype='float16')
    qs=np.empty((count,11),np.float32)
    g=np.empty((count,3),np.float32)
    done=0
    items=[]
    start=time.perf_counter()
    for i,(iid,name) in enumerate(files.items()):
        gray=db.image(name)
        for row in examples(gray,rec['data'][str(iid)],n,a.zoom):
            items.append(row)
            if len(items)==a.batch or done+len(items)==count:
                end=done+len(items)
                pred[done:end],qs[done:end],g[done:end]=apply(net,items,n,a.tta)
                if end//1000!=done//1000 or done==0:print(end,round(time.perf_counter()-start,2),flush=True)
                items.clear()
                done=end
    duration=time.perf_counter()-start
    db.close()
    assert done==count
    pred.flush()
    del pred
    np.save(out/'q.npy',qs)
    np.save(out/'geometry.npy',g)
    record=dict(source=digest(Path(__file__)),phase=digest(Path(__file__).parent/'phase.py'),
           weights=digest(a.work/a.tag/'ema.pt'),proposals=digest(source),meta=meta,
           size=n,tta=a.tta,batch=a.batch,zoom=a.zoom,elapsed=duration,
           peak_mib=torch.cuda.max_memory_reserved()//(2**20),cache={f:digest(out/f)for f in ('p.npy','q.npy','geometry.npy')})
    save(out/'fields.json',record)
    print('completed',count,duration)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['work','root','folder']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--size',type=int,default=160)
    p.add_argument('--zoom',type=float,default=.93)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--tta',type=int,choices=[1,2,4,8],default=4)
    p.add_argument('--out',default='main')
    p.add_argument('--tag',default='dual1')
    run(p.parse_args())
