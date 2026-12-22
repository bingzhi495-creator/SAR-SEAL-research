"""Native-lattice mask experiments. Candidate scores, counts and ranking remain unchanged."""
from pathlib import Path
import sys
from collections import defaultdict
from copy import deepcopy
import time
import json
import numpy as np
from pycocotools import mask as codec
sys.path.insert(0,str(Path(__file__).resolve().parent))
from boundary import torch,modules,read,write,band,Boundary,parser,digest,chunks,setup
STOCK='STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl'


def encode_batch(masks,xy,side):
    # Only windows containing the entire original foreground qualify.
    active=np.pad(masks.transpose(0,2,1),((0,0),(0,0),(1,1)),mode='constant')
    b,c,r=np.nonzero(active[:,:,1:]!=active[:,:,:-1])
    indices=(c+xy[b,1])*side+(r+xy[b,0])
    counts=np.bincount(b,minlength=len(masks))
    bounds=counts.cumsum()
    result=[]
    for i,(lo,hi) in enumerate(zip(np.r_[0,bounds[:-1]],bounds)):
        changes=indices[lo:hi]
        # A mask ending on the last pixel has no terminal background run.
        if len(changes) and changes[-1]==side*side:
            changes=changes[:-1]
        runs=np.diff(np.r_[0,changes,side*side]).astype(np.uint32)
        result.append(dict(size=[side,side],counts=runs))
    return [dict(size=x['size'],counts=x['counts'].decode('ascii'))
            for x in codec.frPyObjects(result,side,side)]


def swap(z,y,k):
    inside=(z>0)
    eligible=band(z)
    a=y.masked_fill(~eligible|inside,-1e5).flatten(1)
    b=y.masked_fill(~eligible|~inside,1e5).flatten(1)
    left,l=a.sort(dim=1,descending=True,stable=True)
    right,r=b.sort(dim=1,stable=True)
    budget=inside.flatten(1).sum(1,keepdim=True)//10
    act=(left[:,:k]>right[:,:k])&(torch.arange(k,device=z.device)[None]<budget)
    p=inside.flatten(1).clone()
    i,j=act.nonzero(as_tuple=True)
    p[i,l[i,j]]=True
    p[i,r[i,j]]=False
    assert torch.equal(p.sum(1),inside.flatten(1).sum(1))
    return p.reshape_as(inside)


def predict(nets,x,mode):
    z=x[:,:1]
    base=z>0
    variants={}
    for k,net in nets.items():
        y=net(x)
        assert torch.isfinite(y).all()
        if mode=='screen':
            variants[k]=y>0
            variants[k+'_half']=z+y>0
            variants[k+'_swap']=swap(z,y,8)
        else:
            votes=[y]
            for angle in range(1,4):
                votes.append(net(x.rot90(angle,(-2,-1))).rot90(-angle,(-2,-1)))
            variants[k]=y>0
            variants[k+'_rot']=torch.stack(votes).mean(0)>0
            for angle in range(4):
                votes.append(net(x.flip(3).rot90(angle,(-2,-1))).rot90(-angle,(-2,-1)).flip(3))
            mean=torch.stack(votes).mean(0)
            variants[k+'_dihedral']=mean>0
            variants[k+'_wider']=mean>-.18
            variants[k+'_tight']=mean>.18
            variants[k+'_force']=1.25*mean-.25*z>0
            variants[k+'_swap']=swap(z,mean,8)
    eligible=band(z)
    frame=torch.ones_like(base)
    frame[:,:,:2,:]=False
    frame[:,:,-2:,:]=False
    frame[:,:,:,:2]=False
    frame[:,:,:,-2:]=False
    # Pixels outside the two-pixel contour and a two-pixel crop rim stay fixed.
    for k,v in variants.items():
        new=torch.where(eligible&frame,v,base) if not k.endswith('_swap') else v
        keep=new.flatten(1).any(1)[:,None,None,None]
        variants[k]=torch.where(keep,new,base)
    return dict(stock=base,**variants)


@torch.no_grad()
def export(a,view,split,nets,folder):
    start=time.perf_counter()
    src=a.dest/str(a.seed)/view/split
    dst=folder/split
    dst.mkdir()
    meta=read(src/'cache.json')
    assert digest(src/STOCK)==meta['sha256']
    rows={r['image_id']:r for r in map(json.loads,(src/STOCK).read_bytes().splitlines())}
    side=800 if split=='dev' else 512
    changes=defaultdict(dict)
    stats=defaultdict(lambda:dict(added=0,deleted=0,masks=0))
    count=0
    for data,loc in chunks(src):
        for i in range(0,len(loc),96):
            ids=loc[i:i+96]
            count+=len(ids)
            xy=np.asarray(ids,dtype=np.int64)[:,2:]
            pred=predict(nets,data[i:i+96].cuda(),a.mode)
            base=pred['stock'][:,0].cpu().numpy()
            for tag,v in pred.items():
                pix=v[:,0].cpu().numpy()
                masks=encode_batch(pix,xy,side)
                stats[tag]['added']+=int((pix&~base).sum())
                stats[tag]['deleted']+=int((~pix&base).sum())
                stats[tag]['masks']+=int(np.any(pix!=base,axis=(1,2)).sum())
                for (iid,r,y,x),rle in zip(ids,masks):
                    ref=rows[iid]['coco'][r]['segmentation']
                    if tag=='stock':
                        assert rle==ref,(iid,r,y,x)
                    elif rle!=ref:
                        assert (iid,r) not in changes[tag]
                        changes[tag][iid,r]=rle
    assert count==meta['windows']
    out=dict(split=split,seed=a.seed,view=view,images=len(rows),windows=count,arms={})
    for tag,stat in stats.items():
        target=dst/tag
        target.mkdir()
        if tag=='stock':
            raw=(src/STOCK).read_bytes()
        else:
            assert len(changes[tag])==stat['masks']
            outrows=deepcopy(rows)
            for (iid,r),m in changes[tag].items():
                outrows[iid]['coco'][r]['segmentation']=m
            raw=b''.join((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode()
                         for r in outrows.values())
        (target/STOCK).write_bytes(raw)
        out['arms'][tag]=dict(**stat,detections=meta['detections'],sha256=digest(target/STOCK))
    out['seconds']=time.perf_counter()-start
    write(dst/'export.json',out)
    print('done',split,view,len(stats),count,round(out['seconds'],1),flush=True)


def run(a):
    setup()
    ops=modules(a.source)
    root=a.dest/str(a.seed)
    nets={}
    for k in a.kinds:
        folder=root/'heads'/k
        meta=read(folder/'train.json')
        assert meta['seed']==a.seed and meta['kind']==k and digest(folder/'net.pt')==meta['sha256']
        net=Boundary(k,ops)
        net.load_state_dict(torch.load(folder/'net.pt',map_location='cpu',weights_only=True),strict=True)
        nets[k]=net.cuda().eval()
    for view in a.views:
        folder=root/a.name/view
        folder.mkdir(parents=True)
        for split in a.splits:
            export(a,view,split,nets,folder)


if __name__=='__main__':
    p=parser()
    p.add_argument('--mode',choices=['screen','augment'],default='screen')
    p.add_argument('--name',default='screen')
    p.add_argument('--views',nargs='+',default=['id'])
    p.add_argument('--splits',nargs='+',default=['dev','rsdd'])
    run(p.parse_args())
