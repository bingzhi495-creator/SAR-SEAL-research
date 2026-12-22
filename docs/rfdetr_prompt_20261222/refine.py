"""Run three public prompt models on a fixed set of proposals, and native pixel correction.
The model geometry follows RSI4EO, see SOURCES.md. Private probability caches are binary16.
"""
import sys,time,argparse
from pathlib import Path
import numpy as np
import torch
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import Archive,read,digest,save,roster,NAMES
from models import load_refiner,SHA256

NAMES_NET=['refiner_r50_context_full','refiner_r101_context_full','refiner_dinov2_context_full']
PIX='pixel_raw_context_full'
MEAN=np.array([.485,.456,.406],dtype='f')[:,None,None]
STD=np.array([.229,.224,.225],dtype='f')[:,None,None]
GRID={n:np.arange(n,dtype='f')+.5 for n in (128,256)}

def crop(gray,box,native=False):
    x,y,u,v=np.asarray(box[:4],dtype='f')
    mid=np.array([(x+u)*.5,(y+v)*.5],dtype='f')
    diam=np.array([u-x,v-y],'f')
    if native:
        side,n=128.,128
        start=np.rint(mid-64)
    else:
        side,n=float(max(96,1.65*max(diam)+4)),256
        start=mid-side/2
    z=n/side
    mat=np.array([[z,0,(.5-start[0])*z-.5],[0,z,(.5-start[1])*z-.5]],'f')
    patch=cv2.warpAffine(gray,mat,(n,n),flags=cv2.INTER_LINEAR)
    delta=(start[:,None]+GRID[n][None]/z-mid[:,None])/np.maximum(2,.55*diam[:,None])
    prompt=np.exp(-.5*(delta[1,:,None]**2+delta[0,None,:]**2))
    gray01=patch[None].astype('f')/255
    image=np.concatenate([(gray01-MEAN)/STD,prompt[None]])
    return image,np.array([*start,side],'f')

def restore(prob,geo,origin,shape,offset=-.5):
    x,y,side=geo
    z=side/prob.shape[0]
    bias=.5*z-.5+offset
    mat=np.array([[z,0,x-origin[0]+bias],[0,z,y-origin[1]+bias]],'f')
    return cv2.warpAffine(prob.astype('f'),mat,shape[::-1],flags=cv2.INTER_LINEAR)

def rows(a):
    db=Archive(a.root)
    prop=read(a.folder/'proposals.json')
    meta=prop['meta']
    names=roster(a.root,a.work,meta['split'],a.manifest)
    assert meta['roster']==NAMES[meta['split']] and [str(i) for i in names]==list(prop['boxes'])
    idx=0
    for iid,f in names.items():
        img=db.image(f)
        for box in prop['boxes'][str(iid)]:
            yield idx,iid,box,img
            idx+=1
    assert idx==meta['detections']
    db.close()

def forward(net,x,k,pixel=None,custom=False):
    raw=[];qs=[]
    x=torch.from_numpy(np.stack(x)).to('cuda',memory_format=torch.channels_last)
    if pixel is not None:p=torch.from_numpy(np.stack(pixel)[:,None]).cuda()
    for i in range(k):
        r=i%4
        def turn(x):
            if i>=4:x=x.flip(-1)
            return x.rot90(r,(2,3)).contiguous(memory_format=torch.channels_last)
        inp=turn(x)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not custom):
            if custom:
                g=(inp[:,:1]*.229+.485).clamp(0,1)
                out=net(g,inp[:,3:])
            elif pixel is not None:
                out=net(inp,turn(p))
            else:
                out,q=net(inp)
                qs.append(q.float().flatten().sigmoid())
        result=out.float().sigmoid().rot90(-r,(2,3))
        raw.append(result.flip(-1) if i>=4 else result)
    masks=torch.stack(raw).mean(0).half().cpu().numpy()
    assert np.isfinite(masks).all()
    quality=torch.stack(qs).mean(0).cpu().numpy() if qs else None
    return masks,quality

def mapped(root,name,size,shape):
    return np.lib.format.open_memmap(root/(name+'.npy'),dtype='float16',mode='w+',shape=(size,*shape))

def open_results(root,name,check=False):
    f=root/(name+'.npy')
    if check:assert digest(f)==read(root/(name+'.json'))['result']
    return np.load(f,mmap_mode='r')

@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prop=a.folder/'proposals.json'
    total=read(prop)['meta']['detections']
    for key in a.nets:
        start=time.perf_counter()
        fn=a.folder/(key+'.json')
        if fn.exists():
            stamp=read(fn)
            assert stamp['proposal']==digest(prop) and stamp['tta']==a.tta
            open_results(a.folder,key,True)
            print('verified existing',key,flush=True)
            continue
        ispix=key=='pixel'
        custom=key=='local'
        if custom:
            from native_head import load_native
            net=load_native(a.work)
            sha='see native training receipt'
        else:
            name=PIX if ispix else NAMES_NET[int(key)]
            net=load_refiner(a.work,name)
            sha=SHA256[name]
        net=net.to('cuda',memory_format=torch.channels_last).eval()
        if ispix:
            sources=[open_results(a.folder,str(i),True) for i in range(3)]
            geo=np.load(a.folder/'geometry.npy')
        n=128 if ispix or custom else 256
        output=mapped(a.folder,key,total,(2 if custom else 1,n,n))
        boxdata=np.empty((total,3),'f')
        quality=np.zeros(total,'f')
        x=[];native=[];done=0
        for i,iid,box,gray in rows(a):
            img,coords=crop(gray,box,n==128)
            boxdata[i]=coords
            x.append(img)
            if ispix:
                m=(sources[0][i,0].astype('f')+sources[1][i,0].astype('f')+2*sources[2][i,0].astype('f'))/4
                coarse=restore(m,geo[i],coords[:2],(128,128))
                xx,yy=map(int,coords[:2])
                coarse[:max(0,-yy)]=0;coarse[:, :max(0,-xx)]=0
                coarse[800-yy:]=0;coarse[:,800-xx:]=0
                native.append(coarse)
            if len(x)==a.batch or i+1==total:
                masks,qs=forward(net,x,a.tta,native if ispix else None,custom)
                output[done:i+1]=masks
                if qs is not None:quality[done:i+1]=qs
                if done//512!=(i+1)//512 or done==0:
                    print(key,i+1,round(time.perf_counter()-start,2),round(float(masks.max()),3),flush=True)
                done=i+1
                x.clear();native.clear()
        assert done==total and np.isfinite(quality).all()
        output.flush()
        del output,net
        torch.cuda.empty_cache()
        geofile=a.folder/('native.npy' if n==128 else 'geometry.npy')
        if geofile.exists():assert np.array_equal(np.load(geofile),boxdata)
        else:np.save(geofile,boxdata)
        qf=a.folder/(key+'_q.npy')
        np.save(qf,quality)
        record=dict(proposal=digest(prop),weight=sha,total=total,tta=a.tta,seconds=time.perf_counter()-start,
                    result=digest(a.folder/(key+'.npy')),geometry=digest(geofile),qualities=digest(qf))
        save(fn,record)
        print('done',key,done,round(record['seconds'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','folder'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--nets',nargs='+',default=['0','1','2','pixel'])
    p.add_argument('--manifest',type=Path)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--tta',type=int,choices=[1,2,4,8],default=4)
    run(p.parse_args())
