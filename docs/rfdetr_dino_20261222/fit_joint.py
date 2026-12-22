"""Matched-budget continuation from a trained two-head model. FIT labels only."""
import math
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dino import (torch,F,nn,Joint,load,modules,arguments,sha,json,encode,images,STOCK,
                  emit,codebook,native_raster,_raster)
from train import fit_rows,sample,ORDER,HungarianMatcher
from experiment import losses,target800
from heads import point_sets,lossfn


def groups(net,a):
    if a.depth>=0:
        model=net.model
        for part in [model.transformer.decoder,model.backbone[0].projector,model.class_embed,
                     model.bbox_embed,model.query_feat,model.refpoint_embed,model.segmentation_head]:
            part.requires_grad_(True)
        enc=model.backbone[0].encoder.encoder
        if a.depth==12:
            enc.requires_grad_(True)
        elif a.depth:
            for layer in enc.encoder.layer[-a.depth:]:
                layer.requires_grad_(True)
            enc.layernorm.requires_grad_(True)
    rates={'detail':5e-5,'quality':1e-4,'decoder':4e-6,'projector':4e-6,
           'segmentation':6e-6,'dino':8e-7,'branch':4e-4}
    param={}
    names={}
    for k,v in net.named_parameters():
        if not v.requires_grad:
            continue
        if k.startswith('heads.'):
            key='detail' if k.startswith('heads.lie.') else 'quality'
        elif k.startswith('model.backbone.0.encoder.'):
            key='dino'
        elif k.startswith('model.backbone.0.projector.'):
            key='projector'
        elif k.startswith('branches.'):
            key='branch'
        elif k.startswith('model.segmentation_head.'):
            key='segmentation'
        else:
            key='decoder'
        param.setdefault(key,[]).append(v)
        names.setdefault(key,[]).append(k)
    assert 'detail' in param and 'quality' in param
    if a.depth>0:
        assert {'dino','projector','decoder','segmentation'}<=param.keys()
    return [dict(name=k,params=v,lr=a.rate*rates[k],peak=a.rate*rates[k]) for k,v in param.items()],names


def quality_loss(logits,z,truth,ids,prob):
    # Matched detail planes are in GT order. Scatter targets to original query slots.
    with torch.no_grad():
        gt=truth>.5
        pred=F.interpolate(z[0,:,None],(800,800),mode='bilinear',align_corners=False)>0
        inter=(pred & gt).sum((1,2,3),dtype=torch.int32)
        union=(pred|gt).sum((1,2,3),dtype=torch.int32).clamp_min(1)
        levels=torch.arange(10,20,device=z.device,dtype=torch.int32)
        hit=(20*inter[:,None]>=levels*union[:,None]).float().mean(-1)
        target=torch.zeros_like(logits)
        target[0,ids]=hit
        weight=.01+.99*prob[... ,0].sigmoid()
        weight[0,ids]=1
    ce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    return (ce*weight).sum()/weight.sum()


def train(a,net,prep,folder,detail_objective=None):
    db,rows=fit_rows(a.root)
    assert 8<=a.limit<=len(rows)
    rows=rows[:a.limit]
    param,names=groups(net,a)
    net.eval()
    net.branches.train()
    opt=torch.optim.AdamW(param,fused=True,weight_decay=1e-4)
    matcher=HungarianMatcher(cost_class=2,cost_bbox=5,cost_giou=2,cost_mask_ce=5,
                             cost_mask_dice=5,mask_point_sample_ratio=16)
    matcher._mask_compact_device_supported=lambda *args,**kwargs:False
    n=math.ceil(len(rows)/4)
    warm=min(30,max(1,n//5))
    stats=dict(seed=a.seed,name=a.name,init=a.init,limit=a.limit,depth=a.depth,sites=a.sites,
               rate=a.rate,initial_heads=net.initial_heads,groups={},steps=n,order=sha(encode([r['image_id'] for r in rows])))
    if detail_objective is not None:
        stats.update(sensor=a.sensor,detector_size=a.size,dense_weight=.8)
    for group in param:
        stats['groups'][group['name']]=dict(count=sum(p.numel() for p in group['params']),peak=group['peak'])
    print('init',stats['groups'],flush=True)
    gen=torch.Generator(device='cuda').manual_seed(ORDER)
    gen2=torch.Generator(device='cuda').manual_seed(ORDER)
    torch.manual_seed(ORDER)
    t=time.perf_counter()
    steps=matched=0
    zero_slots=zero_images=0
    values=[]
    for i,row in enumerate(rows):
        image,target=sample(a.root,db,row)
        batch=prep(image)
        gt=target800(db,row['image_id'])
        if i==0:
            with torch.no_grad():
                net.branches.eval()
                fresh=net.raw(batch)
                if net.branches:
                    # Zero-initialized writes must reproduce an untouched model.
                    net.disabled=True
                    reference=net.model(batch)
                    net.disabled=False
                    delta={k:float((reference[k]-fresh[k]).abs().max()) for k in ('pred_logits','pred_boxes','pred_masks')}
                    assert max(delta.values())==0
                    stats['initial']=delta
                net.branches.train()
        raw=net.raw(batch)
        assert all(torch.isfinite(raw[k]).all() for k in ('pred_masks','pred_logits','pred_boxes'))
        wh=raw['pred_boxes'][0,:,2:].detach()
        assert (wh>=0).all()
        valid=(wh>0).all(-1)
        selected_matcher=matcher
        if not valid.all():
            # At width 52 the outer proposal centers fall outside (.01,.99).
            # RF-DETR zeros invalid proposals. Do not match those to GT or
            # force a positive width. Retain all slots in the classification loss.
            missing=raw['pred_boxes'][0,~valid].detach()
            assert (missing==0).all(),missing[:2]
            original=valid.nonzero().flatten()
            assert len(original)>=len(gt)
            zero_images+=1
            zero_slots+=int((~valid).sum())
            def selected_matcher(outputs,targets,group_detr):
                keep={k:outputs[k][:,original] for k in ('pred_boxes','pred_logits','pred_masks')}
                [(s,t)]=matcher(keep,targets,group_detr=group_detr)
                return [(original.cpu()[s.cpu()],t.cpu())]
        grid=raw
        if raw['pred_masks'].shape[-2:]!=(144,144):
            grid=dict(raw,pred_masks=F.interpolate(raw['pred_masks'],size=(144,144),
                      mode='bilinear',align_corners=False))
        aux,parts,ix=losses(grid,target,gt,selected_matcher,gen,'native')
        ids=ix[0]
        with torch.no_grad():
            pairs=[(ids,torch.arange(len(ids),device=ids.device))]
            _,pack=point_sets(grid,target,pairs,gt,{'native'},gen2)
        z=net.detail(ids)
        q=net.quality(raw)
        detail=(detail_objective(z,gt,pack['native']) if detail_objective is not None
                else lossfn(z,pack['native']))
        qual=quality_loss(q,z,gt,ids,raw['pred_logits'])
        # Auxiliary supervision keeps the native 144 grid and box/label paths active.
        loss=detail+.5*aux.mean()+.5*qual
        assert torch.isfinite(loss)
        (loss/min(4,a.limit-i//4*4)).backward()
        matched+=len(ids)
        values.append(torch.stack([detail.detach(),aux.mean().detach(),qual.detach()]))
        if (i+1)%4 and i+1<len(rows):
            continue
        factor=min(1.,(steps+1)/warm)*(.05+.95*(1+math.cos(math.pi*max(0,steps+1-warm)/max(1,n-warm)))/2)
        for group in opt.param_groups:
            group['lr']=factor*group['peak']
            norm=nn.utils.clip_grad_norm_(group['params'],.1,error_if_nonfinite=True)
            if steps<2:
                k=group['name']
                assert norm>0,(k,norm)
                record=stats['groups'][k]
                record['grad'+str(steps+1)]=float(norm)
                if steps==1:
                    record['active']=[name for name,p in zip(names[k],group['params'],strict=True)
                                      if p.grad is not None and p.grad.abs().max()>0]
        if not steps:
            before={g['name']:[p.detach().clone() for p in g['params']] for g in param}
        opt.step()
        if not steps:
            for group in param:
                k=group['name']
                change=max(float((p.detach()-v).abs().max()) for p,v in zip(group['params'],before[k],strict=True))
                stats['groups'][k]['first_update']=change
                assert change>0,k
            del before
        opt.zero_grad(set_to_none=True)
        steps+=1
        if steps in (1,2,10,n) or steps%40==0:
            print(steps,matched,round(time.perf_counter()-t,1),torch.stack(values[-16:]).mean(0).tolist(),flush=True)
    assert steps==n
    save={k:v.detach().cpu() for k,v in net.named_parameters() if v.requires_grad}
    save.update({k:v.detach().cpu() for k,v in net.named_buffers() if k.startswith('branches.')})
    assert all(torch.isfinite(p).all() for p in save.values())
    path=folder/'updates.pt'
    torch.save(save,path)
    stats.update(invalid_slots=zero_slots,images_with_invalid=zero_images,
                 sha256=sha(path.read_bytes()),matched=matched,loss_means=torch.stack(values).mean(0).tolist(),
                 seconds=time.perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (folder/'train.json').write_bytes(encode(stats))
    print('trained',matched,round(stats['seconds'],1),stats['peak_mib'],flush=True)


def restore(net,folder,info):
    path=folder/'updates.pt'
    assert sha(path.read_bytes())==info['sha256'] and info['initial_heads']==net.initial_heads
    data=torch.load(path,map_location='cpu',weights_only=True)
    expected={k for k,v in net.named_parameters() if v.requires_grad}
    expected.update(k for k,v in net.named_buffers() if k.startswith('branches.'))
    assert expected==data.keys()
    status=net.load_state_dict(data,strict=False)
    assert not status.unexpected_keys
    net.eval()
    net.requires_grad_(False)


@torch.no_grad()
def evaluate(a,net,prep,folder,split):
    dst=folder/split
    dst.mkdir()
    t=time.perf_counter()
    total=0
    for i,(row,image) in enumerate(images(a,split),1):
        prob,z,b=net(prep(image))
        assert all(torch.isfinite(v).all() for v in (prob,z,b))
        code=codebook(prob[0])
        ids=code[0]
        planes=z[0,ids]
        masks=_raster(planes) if split=='dev' else native_raster(planes,image.size[::-1])
        emit(dst,row['image_id'],code,dict(zip(ids,masks,strict=True)))
        total+=len(ids)
        if i%300==0:
            print(split,i,round(time.perf_counter()-t,1),flush=True)
    assert i=={'dev':705,'rsdd':74}[split]
    report=dict(split=split,images=i,detections=total,sha256=sha((dst/STOCK).read_bytes()),
                seconds=time.perf_counter()-t)
    (dst/'export.json').write_bytes(encode(report))
    print('done',report,flush=True)


def run(a):
    folder=a.work/str(a.seed)/a.name
    ops=modules(a.source)
    model,prep=load(a)
    if not a.replay:
        folder.mkdir(parents=True)
        net=Joint(model,ops,a.prior/str(a.seed)/'fine',a.sites,a.init)
        train(a,net,prep,folder)
    else:
        info=json.loads((folder/'train.json').read_bytes())
        a.depth=info['depth']
        net=Joint(model,ops,a.prior/str(a.seed)/'fine',info['sites'],info['init'])
        groups(net,a)
    info=json.loads((folder/'train.json').read_bytes())
    restore(net,folder,info)
    for split in a.evaluate:
        evaluate(a,net,prep,folder,split)
    net.close()


if __name__=='__main__':
    p=arguments()
    p.add_argument('--replay',action='store_true')
    p.add_argument('--evaluate',nargs='*',default=['dev','rsdd'])
    run(p.parse_args())
