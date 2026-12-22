"""Fit residual modules inside RF-DETR with dynamic assignment. No DEV labels here."""
import argparse
from pathlib import Path
import sys
import math
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import Fusion,make_arms,modules,torch,F
from engine import parser, load, images, encode, sha, STOCK, json, np, native, raster
from train import fit_rows,sample,HungarianMatcher,ORDER,point_sample
from raster import records

SCREEN=('d1-conv d1-lie d4-shuffle neck-conv neck-shuffle neck-cbam neck-tem '
        'neck-snake neck-ps q2-mlp q2-grid q2-lie q4-grid m1-conv m1-lie m4-shuffle post-lie').split()


def target800(db,iid):
    y=torch.from_numpy(np.stack([db.annToMask(a) for a in db.imgToAnns[iid]]))[:,None].float()
    valid=torch.ones(len(y),dtype=torch.bool)
    for mode in ['nearest','nearest-exact']:
        valid &= F.interpolate(y,(576,576),mode=mode).flatten(1).any(1)
    return y[valid].cuda()


def iou_term(b,t):
    left=b[...,:2]-b[...,2:]/2
    right=left+b[...,2:]
    lo=t[...,:2]-t[...,2:]/2
    hi=lo+t[...,2:]
    overlap=(torch.minimum(right,hi)-torch.maximum(left,lo)).clamp_min(0).prod(-1)
    union=b[...,2:].prod(-1)+t[...,2:].prod(-1)-overlap
    cover=(torch.maximum(right,hi)-torch.minimum(left,lo)).prod(-1)
    return overlap/union.clamp_min(1e-8)-(cover-union)/cover.clamp_min(1e-8)


def losses(raw,target,native,matcher,g,mode):
    pred=raw['pred_masks']
    k=len(pred)
    n=len(target['boxes'])
    assert n==len(native)>0
    matches=matcher(raw,[target]*k,group_detr=1)
    # Put queries in GT order. Reuse proposals across arms, never reuse a query id.
    ids=torch.stack([s[t.argsort()] for s,t in matches]).to(pred.device)
    assert ids.shape==(k,n)
    ii=torch.arange(k,device=pred.device)[:,None]
    m=pred[ii,ids].reshape(k*n,1,144,144)
    with torch.no_grad():
        proposals=torch.rand(n,3888,2,device=m.device,generator=g).repeat(k,1,1)
        uncertainty=point_sample(m,proposals,align_corners=False)[:,0].abs()
        near=uncertainty.topk(972,largest=False).indices
        random=torch.rand(n,324,2,device=m.device,generator=g).repeat(k,1,1)
        coords=torch.cat([proposals.gather(1,near[...,None].expand(-1,-1,2)),random],1)
        labels=native if mode!='std' else target['masks'][:,None].float()
        y=point_sample(labels,coords.reshape(k,n,1296,2).permute(1,0,2,3).reshape(n,-1,2),
                       mode='nearest',align_corners=False)[:,0].reshape(n,k,1296).transpose(0,1)
    logits=point_sample(m,coords,align_corners=False)[:,0].reshape(k,n,1296)
    p=logits.sigmoid()
    dice=1-((2*(p*y).sum(-1)+1)/((p+y).sum(-1)+1)).mean(-1)
    ce=F.binary_cross_entropy_with_logits(logits,y,reduction='none').mean((1,2))
    boxes=raw['pred_boxes'][ii,ids]
    truth=target['boxes'].unsqueeze(0)
    giou=iou_term(boxes,truth)
    box=5*(boxes-truth).abs().sum(-1).mean(-1)+2*(1-giou).mean(-1)
    cls=raw['pred_logits'][:,:,0]
    with torch.no_grad():
        z=torch.zeros_like(cls)
        z[ii,ids]=1.
    f=F.binary_cross_entropy_with_logits(cls,z,reduction='none')*(cls.sigmoid()-z).square()
    focal=(f*(.75-.5*z)).sum(-1)/n
    total=5*(ce+dice)+(0 if mode=='mask' else .25)*(box+2*focal)
    return total,torch.stack([ce,dice,box,focal],-1).detach(),ids


def train(a,model,prep,ops,folder):
    folder.mkdir(parents=True)
    arms=make_arms(a.arms,ops,a.init)
    db,rows=fit_rows(a.root)
    assert 0<a.limit<=len(rows)
    rows=rows[:a.limit]
    matcher=HungarianMatcher(cost_class=2,cost_bbox=5,cost_giou=2,cost_mask_ce=5,
                             cost_mask_dice=5,mask_point_sample_ratio=16)
    # The optional CUDA assignment extension is absent. Keep the native full
    # cost calculation and its SciPy assignment path for every batch width.
    matcher._mask_compact_device_supported=lambda *args,**kwargs: False
    g=torch.Generator(device='cuda').manual_seed(ORDER)
    opts={k:torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4,fused=True) for k,m in arms.items()}
    receipt=dict(seed=a.seed,init=a.init,limit=a.limit,lr=a.lr,mode=a.mode,
                 order=sha(encode([r['image_id'] for r in rows])),arms={})
    for k,v in arms.items():
        receipt['arms'][k]=dict(params=sum(p.numel() for p in v.parameters() if p.requires_grad))
    print('training',a.group,a.seed,a.limit,a.arms,flush=True)
    torch.manual_seed(ORDER)
    nsteps=math.ceil(len(rows)/4)
    warm=min(30,max(1,nsteps//5))
    steps=matched=0
    t=time.perf_counter()
    history=[]
    net=None
    for i,row in enumerate(rows):
        image,target=sample(a.root,db,row)
        batch=prep(image)
        if i==0:
            with torch.no_grad():
                base=model(batch)
            net=Fusion(model,arms)
        raw=net(batch)
        if i==0:
            receipt['initial']={k:float((v.detach()-base[k]).abs().max()) for k,v in raw.items()}
            receipt['lane_max']={k:float((v.detach()-v[:1].detach()).abs().max()) for k,v in raw.items()}
            print('identity',receipt['initial'],receipt['lane_max'],flush=True)
            assert max(receipt['lane_max'].values())<.001
            del base
        total,pieces,ids=losses(raw,target,target800(db,row['image_id']),matcher,g,a.mode)
        matched+=ids.shape[1]
        history.append(pieces)
        (total.sum()/min(4,len(rows)-(i//4)*4)).backward()
        if (i+1)%4 and i+1<len(rows):
            continue
        lr=a.lr*min(1.,(steps+1)/warm)*(.05+.95*(1+math.cos(math.pi*max(0,steps-warm+1)/max(1,nsteps-warm)))/2)
        norms=[]
        for k,v in arms.items():
            norm=torch.nn.utils.clip_grad_norm_(v.parameters(),.1)
            norms.append(norm)
            if steps<2:
                receipt['arms'][k]['grad'+str(steps+1)]=float(norm)
                if steps==1:
                    receipt['arms'][k]['active']=[name for name,p in v.named_parameters()
                                                   if p.grad is not None and p.grad.abs().max()>0]
            opts[k].param_groups[0]['lr']=lr
            opts[k].step()
            opts[k].zero_grad(set_to_none=True)
        assert torch.isfinite(torch.stack(norms)).all() and (steps or min(float(t) for t in norms)>0)
        steps+=1
        if steps in (1,5,10) or steps%50==0 or steps==nsteps:
            print('step',steps,i+1,matched,round(time.perf_counter()-t,1),
                  round(torch.cuda.max_memory_allocated()/2**20),round(float(total.detach().mean()),4),flush=True)
    net.close()
    assert all(p.grad is None for p in model.parameters())
    values=torch.stack(history).mean(0).tolist()
    for j,(name,arm) in enumerate(arms.items()):
        path=folder/(name+'.pt')
        torch.save(arm.state_dict(),path)
        receipt['arms'][name].update(sha256=sha(path.read_bytes()),mean_ce_dice_box_focal=values[j])
    receipt.update(steps=steps,matched=matched,seconds=time.perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (folder/'train.json').write_bytes(encode(receipt))
    print('trained',steps,matched,flush=True)


def restore(a,ops,folder):
    settings=json.loads((folder/'train.json').read_bytes())
    assert a.seed==settings['seed']
    tags=a.select or list(settings['arms'])
    arms=make_arms(tags,ops,settings['init'])
    for name,arm in arms.items():
        path=folder/(name+'.pt')
        assert settings['arms'][name]['sha256']==sha(path.read_bytes())
        arm.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        arm.eval().requires_grad_(False)
    return arms


@torch.no_grad()
def evaluate(a,model,prep,ops,folder):
    arms=restore(a,ops,folder)
    if not a.select:
        arms={'base':make_arms(['base'],ops,0)['base'],**arms}
    net=Fusion(model,arms)
    dst=folder/a.split
    for tag in arms:
        (dst/tag).mkdir(parents=True)
    report=dict(seed=a.seed,split=a.split,arms={},check={})
    t=time.perf_counter()
    counts=[0]*len(arms)
    for i,(row,im) in enumerate(images(a,a.split),1):
        batch=prep(im)
        raw=net(batch)
        if a.split=='dev':
            assert im.size==(800,800)
            stocks=records(raw,[row]*len(arms))
        else:
            assert im.size==(512,512)
            stocks=[]
            for j in range(len(arms)):
                single={k:v[j:j+1] for k,v in raw.items()}
                ids,ranks,probs=native(single)
                planes=single['pred_masks'][0,ids]
                assert torch.isfinite(planes).all()
                masks=raster(planes,im.size[::-1])
                dets=[dict(image_id=row['image_id'],category_id=1,score=probs[idx],segmentation=r)
                      for idx,r in zip(ids,masks,strict=True)]
                stocks.append(dict(image_id=row['image_id'],raw_query_count=164,native_count=100,
                                   unmapped_slot1_count=100-len(ids),native_ranks=ranks,coco=dets))
        if i==1:
            net.close()
            for j,(tag,arm) in enumerate(arms.items()):
                single=Fusion(model,{tag:arm})
                exact=single(batch)
                single.close()
                report['check'][tag]={k:float((v[j]-exact[k][0]).abs().max()) for k,v in raw.items()}
                if tag=='base':
                    original=model(batch)
                    assert all(torch.equal(original[k],exact[k]) for k in exact)
            print('first check',report['check'],flush=True)
            net=Fusion(model,arms)
        for j,(tag,stock) in enumerate(zip(arms,stocks,strict=True)):
            counts[j]+=len(stock['coco'])
            with (dst/tag/STOCK).open('ab') as fp:
                fp.write(encode(stock))
        if i==1 or i%100==0:
            print('eval',i,round(time.perf_counter()-t,1),flush=True)
        if i==a.eval_limit:
            break
    net.close()
    assert i==min(a.eval_limit,705 if a.split=='dev' else 74)
    for j,name in enumerate(arms):
        report['arms'][name]=dict(sha256=sha((dst/name/STOCK).read_bytes()),detections=counts[j])
    report.update(images=i,seconds=time.perf_counter()-t)
    (dst/('export'+a.suffix+'.json')).write_bytes(encode(report))
    print('exported',i,counts,flush=True)


if __name__=='__main__':
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--group',required=True)
    p.add_argument('--task',choices=['train','eval','both'],default='both')
    p.add_argument('--limit',type=int,default=640)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--mode',choices=['native','std','mask'],default='native')
    p.add_argument('--arms',nargs='+',default=SCREEN)
    p.add_argument('--select',nargs='+')
    p.add_argument('--split',choices=['dev','rsdd'],default='dev')
    p.add_argument('--suffix',default='')
    p.add_argument('--eval-limit',type=int,default=705)
    p.add_argument('--init',type=int,default=5217)
    a=p.parse_args()
    assert len(a.arms)==len(set(a.arms)) and 'base' not in a.arms
    model,prep=load(a)
    ops=modules(a.source)
    folder=a.work/str(a.seed)/a.group
    if a.task!='eval':
        train(a,model,prep,ops,folder)
    if a.task!='train':
        evaluate(a,model,prep,ops,folder)
