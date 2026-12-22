"""Capture the completed joint model at the original SAR lattice. Labels only in FIT."""
from pathlib import Path
import sys
import time
import json
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'rfdetr_dino_20261222')]
from readout import (torch,model_for,inputs,render,resize,_raster,native_raster,
        emit,codebook,STOCK,sha,encode,images,to_tensor)
from engine import parser
from train import fit_rows,sample
from experiment import target800

W=80
FLOOR=.02
FLIPS={'id':None,'h':Image.Transpose.FLIP_LEFT_RIGHT,'v':Image.Transpose.FLIP_TOP_BOTTOM,
       'r':Image.Transpose.ROTATE_90,'t':Image.Transpose.TRANSPOSE,
       'u':Image.Transpose.ROTATE_180,'l':Image.Transpose.ROTATE_270,'a':Image.Transpose.TRANSVERSE}


def undo(t,view):
    if view=='h':return t.flip(-1)
    if view=='v':return t.flip(-2)
    if view=='r':return t.rot90(-1,(-2,-1))
    if view=='u':return t.flip((-2,-1))
    if view=='l':return t.rot90(1,(-2,-1))
    if view=='a':return t.transpose(-2,-1).flip((-2,-1))
    if view=='t':return t.transpose(-2,-1)
    return t


def capture(net,prep,image,view,side,eval_mode):
    work=image if view=='id' else image.transpose(FLIPS[view])
    raw=net.raw(prep(work))
    prob=raw['pred_logits'][0].sigmoid()
    q=net.quality(raw)[0].sigmoid()
    ids=set()
    for a in (.45,.8,1.,.65):
        p=prob.clone()
        p[:,0]=(1-a)*prob[:,0]+a*q
        selection=codebook(p)
        ids.update(selection[0])
    chosen,ranks,scores=selection
    if eval_mode and not chosen:
        return selection,{},None,None
    top=sum(s>=FLOOR for s in scores)
    if not eval_mode:
        ids=set(chosen[:top])
    ids=sorted(ids)
    if not ids or (not eval_mode and not top):
        return None
    data=inputs(net,ids)
    coarse=resize(data[0],624)
    z=render(net.heads['lie'],data,net.rgb,624)
    assert torch.isfinite(z).all()
    order=[ids.index(qid) for qid in (chosen if eval_mode else chosen[:top])]
    y=undo((coarse+1.5*(z-coarse))[0,order]+.25,view).contiguous()
    rles=None
    if eval_mode:
        rles=_raster(y) if side==800 else native_raster(y,(side,side))
        rles=dict(zip(chosen,rles,strict=True))
    full=resize(y[None,:top],side)[0] if top else None
    low=resize(undo(coarse[:,order[:top]],view),side)[0] if top else None
    return selection,rles,full,low


def windows(image,full,low,truth=None):
    records=[]
    if full is None:return records
    side=image.width
    mask=full>0
    yy=mask.any(2)
    xx=mask.any(1)
    extent=lambda p:(p.int().argmax(1),side-p.flip(1).int().argmax(1))
    x0,x1=extent(xx)
    y0,y1=extent(yy)
    areas=mask.sum((1,2))
    eligible=(areas>=16)&(x1-x0<=W-8)&(y1-y0<=W-8)
    gtids=None
    if truth is not None:
        gt=truth[:,0].flatten(1)
        inter=mask.float().flatten(1)@gt.T
        iou=inter/(gt.sum(1)[None]+areas[:,None]-inter).clamp_min(1)
        # Greedy in detector order. Only one training patch per matched GT.
        ids=[]
        for i,row in enumerate(iou):
            j=int(row.argmax())
            if row[j]>=.50:
                iou[:,j]=0
                ids.append(j)
            else:
                ids.append(-1)
        gtids=ids
    gray=to_tensor(image).mean(0).cuda()
    xpos=((x0+x1-W)//2).clamp(0,side-W).tolist()
    ypos=((y0+y1-W)//2).clamp(0,side-W).tolist()
    for i in eligible.nonzero().flatten().tolist():
        if gtids is not None and gtids[i]<0:continue
        x,y=xpos[i],ypos[i]
        s=np.s_[y:y+W,x:x+W]
        channels=[full[i][s],low[i][s],gray[s]]
        if gtids is not None:channels.append(truth[gtids[i],0][s])
        records.append(((i,y,x),torch.stack(channels)))
    return records


def paths(a,split):
    if split=='fit':
        db,rows=fit_rows(a.root)
        for r in rows:
            image,_=sample(a.root,db,r)
            yield r,image,target800(db,r['image_id'])
    else:
        for r,image in images(a,split):
            yield r,image,None


@torch.no_grad()
def run(a):
    torch.backends.cuda.matmul.allow_tf32=False
    net,prep=model_for(a)
    for view in a.views:
        for split in a.splits:
            assert view=='id' or split!='fit'
            p=a.dest/str(a.seed)/view/split
            p.mkdir(parents=True)
            start=time.perf_counter()
            count=seen=top=0
            packed=[]
            idx=[]
            files={}
            def flush():
                if not packed:return
                dst=p/('chunk%03d.pt'%len(files))
                # Native logit is kept in float32 to preserve its sign near zero.
                data=torch.stack(packed).cpu().contiguous()
                assert torch.isfinite(data).all()
                torch.save(dict(inputs=data,index=idx),dst)
                files[dst.name]=dict(sha256=sha(dst.read_bytes()),count=len(idx))
                idx.clear()
                packed.clear()
            for n,(r,im,gt) in enumerate(paths(a,split),1):
                iid=r['image_id']
                assert im.width==im.height==(512 if split=='rsdd' else 800)
                item=capture(net,prep,im,view,im.width,split!='fit')
                if item is None:
                    assert split=='fit'
                    continue
                code,rles,full,low=item
                if split!='fit':emit(p,iid,code,rles)
                seen+=len(code[0])
                top+=0 if full is None else len(full)
                for (rank,y,x),data in windows(im,full,low,gt):
                    idx.append([int(iid),rank,y,x])
                    packed.append(data)
                    count+=1
                if len(idx)>=512:flush()
                if n%250==0:print(split,view,n,count,round(time.perf_counter()-start,1),flush=True)
            flush()
            assert n==dict(fit=2937,dev=705,rsdd=74)[split] and count>0
            report=dict(seed=a.seed,split=split,view=view,images=n,windows=count,selected=top,
                detections=seen,minimum_score=FLOOR,width=W,files=files,
                seconds=time.perf_counter()-start)
            if split!='fit':
                report['sha256']=sha((p/STOCK).read_bytes())
                if view=='id':
                    base=a.work/str(a.seed)/'cf'/split
                    assert report['sha256']==json.loads((base/'export.json').read_bytes())['arms']['boost_lower']['sha256']
            (p/'cache.json').write_bytes(encode(report))
            print('completed',split,view,count,report['seconds'],flush=True)
    net.close()


if __name__=='__main__':
    p=parser()
    p.set_defaults(size=624,checkpoint='sarfit',rate=.15)
    for k in ('dest','prior','source'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--views',nargs='+',choices=list(FLIPS),default=['id'])
    p.add_argument('--splits',nargs='+',default=['dev','rsdd','fit'])
    run(p.parse_args())
