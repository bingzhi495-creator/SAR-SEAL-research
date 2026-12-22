"""Run VAL552 or predict one 800px image with a fixed native detector.

Usage in Python:
    net = load_detector(work).to("cuda", memory_format=torch.channels_last)
    boxes = predict(net, gray)    # uint8 (800, 800) -> list of [x1,y1,x2,y2,score]

Use the supplied model under the same precision and view stack as the VAL run.
"""
from pathlib import Path
import sys
import time
import os
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import nms

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from det_cnn_data import arguments, Archive, names, NAMES, TRAIN, digest, read, save
from det_cnn import load_detector, LIMIT, MEAN, S

SCALES = (800, 1024, 1280, 640)
MIN_SCORE = .005
CONFIG = {
    'single': ((800,),1),
    'r4': ((800,),4),
    'multi': (SCALES,4),
}


def _candidate_lattice(cls, reg):
    """Peak discovery followed by local weighted regression in the original map coordinates."""
    n, _, h, w = cls.shape
    raw = cls.float()
    obj = raw[:,0]
    q = raw[:,1].sigmoid()
    conf = (2 * obj).sigmoid() * q
    peaks = (obj == F.max_pool2d(obj[:,None], 3, 1, 1)[:,0])
    conf = conf.masked_fill(~peaks, 0)
    score, ix = conf.flatten(1).topk(192, dim=1)
    x, y = ix % w, ix // w
    ax = torch.tensor([0,-1,0,1,-1,1,-1,0,1], device=ix.device)
    ay = torch.tensor([0,-1,-1,-1,0,0,1,1,1], device=ix.device)
    sx = x[:,:,None] + ax
    sy = y[:,:,None] + ay
    valid = (sx>=0)&(sy>=0)&(sx<w)&(sy<h)
    b = torch.arange(n,device=ix.device)[:,None,None]
    flat = b*h*w + sy.clamp(0,h-1)*w + sx.clamp(0,w-1)
    deltas = reg.float().permute(0,2,3,1).reshape(-1,4)[flat]
    centers = (torch.stack([sx,sy],dim=-1)+.5 + deltas[...,:2])*S
    extent = MEAN*deltas[...,2:].clamp(-3.,3.5).exp()
    low, high = centers-.5*extent, centers+.5*extent
    overlap = (torch.minimum(high,high[:,:,:1])-torch.maximum(low,low[:,:,:1])).clamp_min(0).prod(-1)
    area = extent.prod(-1)
    iou = overlap/(area+area[:,:,:1]-overlap).clamp_min(1e-5)
    weights = valid * obj.flatten()[flat].sigmoid().pow(3) * q.flatten()[flat].square() * iou.square()
    weights = weights.masked_fill(iou < .45, 0)
    weights = weights/weights.sum(2,keepdim=True).clamp_min(1e-12)
    xy = (torch.cat([low,high],-1)*weights.unsqueeze(-1)).sum(dim=2)
    return torch.cat([xy,score.unsqueeze(-1)],-1).cpu().numpy()


def _invert(boxes, k, side):
    out=boxes[boxes[:,4]>=MIN_SCORE].copy()
    if not len(out):
        return out
    out[:,:4]*=800./side
    out[:,:4]=out[:,:4].clip(0.,800.)
    for _ in range(k):
        out[:,:4]=np.column_stack([800-out[:,3],out[:,0],800-out[:,1],out[:,2]])
    out=out[(out[:,2]>out[:,0])&(out[:,3]>out[:,1])]
    t=torch.from_numpy(out)
    pick=nms(t[:,:4].contiguous(), t[:,4].contiguous(), .52).numpy()
    return out[pick[:100]]


def fuse(rows):
    if len(rows)==1:
        return rows[0].tolist()
    all_boxes=np.concatenate(rows)
    if not len(all_boxes):
        return []
    ids=np.repeat(np.arange(len(rows)),[len(d) for d in rows])
    a=torch.from_numpy(all_boxes)
    selected=nms(a[:,:4].contiguous(),a[:,4].contiguous(),.48).numpy()
    xy=all_boxes[:,:4]
    peak=xy[selected]
    area=(xy[:,2:]-xy[:,:2]).prod(1)
    common=(np.minimum(xy[:,None,2:],peak[None,:,2:])-np.maximum(xy[:,None,:2],peak[None,:,:2]))
    inter=common.clip(min=0).prod(-1)
    iou=inter/(area[:,None]+area[None,selected]-inter).clip(min=1.e-7)
    target=iou.argmax(1)
    match=iou[np.arange(len(iou)),target]
    slots=target*len(rows)+ids
    rank=np.argsort(-match*all_boxes[:,4],kind='stable')
    keep=rank[np.unique(slots[rank],return_index=True)[1]]
    keep=keep[match[keep]>=.48]
    scores=all_boxes[keep,4]
    idx=target[keep]
    wt=scores**1.5
    def add(values):
        return np.bincount(idx,weights=values,minlength=len(selected))
    denom=add(wt)
    coords=np.column_stack([add(wt*xy[keep,j])/denom for j in range(4)])
    mean=add(scores)/len(rows)
    agree=add(wt*match[keep])/denom
    conf=(.8*mean+.2*all_boxes[selected,4])*(.7+.3*agree)
    order=np.argsort(-conf,kind='stable')[:100]
    output=np.column_stack((coords,conf))[order]
    output[:,:4]=output[:,:4].clip(0,800)
    assert np.isfinite(output).all() and np.all(output[:,2:4]>output[:,:2])
    return output[output[:,4]>=MIN_SCORE].tolist()


@torch.inference_mode()
def detect_views(net, gray, sizes, views):
    if gray.dtype!=np.uint8 or gray.shape!=(800,800):
        raise ValueError('Expected a native uint8 grayscale 800 x 800 image')
    device=next(net.parameters()).device
    base=torch.from_numpy(np.ascontiguousarray(gray)).to(device).float()[None,None]/255.
    proposals={}
    for size in sizes:
        work=base if size==800 else F.interpolate(base,size=(size,size),mode='bilinear',align_corners=False)
        batch=torch.cat([work.rot90(k,(-2,-1)) for k in range(views)],dim=0)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
            cls,reg,_=net(batch)
        boxes=_candidate_lattice(cls,reg)
        if not np.isfinite(boxes).all():
            raise FloatingPointError('Non-finite proposals')
        for k in range(views):
            proposals[size,k]=_invert(boxes[k],k,size)
    return proposals


def predict(model, gray, profile='multi'):
    sizes,views=CONFIG[profile]
    proposals=detect_views(model,gray,sizes,views)
    return fuse(list(proposals.values()))


def run(args):
    torch.cuda.set_per_process_memory_fraction(LIMIT)
    torch.set_num_threads(1)
    started=time.perf_counter()
    net=load_detector(args.work,args.tag).to('cuda',memory_format=torch.channels_last)
    # Only use image names and their IDs in the VAL inference path.
    label=args.root/'annotations/train2017.json'
    assert digest(label)==TRAIN
    known={item['file_name']:item['id'] for item in read(label)['images']}
    roster=names(args.lists,'val')
    source=Archive(args.root)
    use=list(CONFIG) if args.profile=='all' else [args.profile]
    sizes,views=CONFIG[use[-1]]
    target=args.work/args.directory
    target.mkdir(exist_ok=True)
    by_arm={key:{} for key in use}
    start=time.perf_counter()
    for n,filename in enumerate(roster,1):
        image=source.image(filename)
        result=detect_views(net,image,sizes,views)
        ident=str(known[filename])
        for profile in use:
            scales,count=CONFIG[profile]
            by_arm[profile][ident]=fuse([result[s,k] for s in scales for k in range(count)])
        if n%100==0:
            print('decoded',n,round(time.perf_counter()-start,3),flush=True)
    seconds=time.perf_counter()-start
    source.close()
    info=dict(images=len(roster),roster=NAMES['val'],checkpoint=args.tag,
              weights=digest(args.work/(args.tag+'.pt')),script=digest(Path(__file__)),
              precision='BF16 autocast',GPU=torch.cuda.get_device_name(),net_forwards_per_image=len(sizes)*views,
              peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,decode_seconds=seconds,
              images_per_second=len(roster)/seconds,arms={})
    for profile,rows in by_arm.items():
        assert len(rows)==552
        filename='val.json' if profile=='multi' else 'val_'+profile+'.json'
        out=target/filename
        save(out,rows)
        info['arms'][profile]=dict(images=len(rows),scores=sum(map(len,rows.values())),
                          scales=CONFIG[profile][0],rotations=CONFIG[profile][1],sha256=digest(out))
    info['elapsed_seconds']=time.perf_counter()-started
    save(target/'predict.json',info)
    print(info,flush=True)


if __name__=='__main__':
    p=arguments()
    p.add_argument('--tag',default='final')
    p.add_argument('--profile',choices=['all',*CONFIG],default='all')
    p.add_argument('--directory',default='.')
    run(p.parse_args())
