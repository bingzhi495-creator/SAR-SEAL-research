"""Train and replay query quality and detail branches inside the unthresholded head."""
from pathlib import Path
import sys
import math
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import torch,F,modules,nn
from detail import Detail
from engine import load,parser,encode,sha,images,STOCK,json,np,raster as native_raster
from train import Tap,fit_rows,sample,ORDER,HungarianMatcher
from heads import rgb_from,point_sets,lossfn,native_gt
from query_quality import Quality,quality_loss
from raster import _raster


class OutputTap(Tap):
    def __init__(self,model):
        super().__init__(model.segmentation_head)
        self.handles+=(model.class_embed.register_forward_hook(self.decoder),)

    def decoder(self,module,x,y):
        self.hs=x[0][-1]


def build(names,ops,tap,init):
    arms={}
    for name in names:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(init)
            block=Quality(name[2:],ops) if name.startswith('Q-') else Detail(name,ops,tap.head)
            arms[name]=block.cuda()
    return arms


def quality(head,tap,raw,rgb):
    return head(tap.hs,tap.after,raw['pred_masks'],raw['pred_boxes'],raw['pred_logits'],rgb)


def mask(head,tap,rgb,ids):
    return head(tap.head,tap.before,tap.q[:,ids],tap.hs[:,ids],rgb)


def train(a,folder,model,prep,tap,ops):
    folder.mkdir(parents=True)
    arms=build(a.arms,ops,tap,a.init)
    db,rows=fit_rows(a.root)
    assert 0<a.limit<=len(rows)
    rows=rows[:a.limit]
    opts={k:torch.optim.AdamW(v.parameters(),lr=a.lr,weight_decay=.0001,fused=True) for k,v in arms.items()}
    matcher=HungarianMatcher(cost_class=2,cost_bbox=5,cost_giou=2,cost_mask_ce=5,
                             cost_mask_dice=5,mask_point_sample_ratio=16)
    receipt=dict(seed=a.seed,init=a.init,limit=a.limit,lr=a.lr,quality_lr=a.quality_lr,
                 order=sha(encode([r['image_id'] for r in rows])),arms={})
    for k,v in arms.items():
        receipt['arms'][k]=dict(params=sum(p.numel() for p in v.parameters() if p.requires_grad))
    torch.manual_seed(ORDER)
    g=torch.Generator(device='cuda').manual_seed(ORDER)
    steps=count=0
    n=math.ceil(len(rows)/4)
    losses={k:[] for k in arms}
    t=time.perf_counter()
    print('start',a.seed,a.arms,flush=True)
    for i,row in enumerate(rows):
        image,target=sample(a.root,db,row)
        with torch.no_grad():
            batch=prep(image)
            raw=model(batch)
            rgb=rgb_from(batch)
            pairs=matcher(raw,[target],group_detr=1)
            native=native_gt(db,row['image_id'])
            ids,packs=point_sets(raw,target,pairs,native,{'native'},g)
            gt_order=ids[pairs[0][1].argsort().cuda()][None]
            count+=len(ids)
        for name,head in arms.items():
            if name.startswith('Q-'):
                qlogits=quality(head,tap,raw,rgb)
                loss=quality_loss(qlogits,raw['pred_masks'],raw['pred_logits'],gt_order,native)
            else:
                z=mask(head,tap,rgb,ids)
                if i==0:
                    ref=F.interpolate(raw['pred_masks'][:,ids],size=z.shape[-2:],mode='bilinear',align_corners=False)
                    receipt['arms'][name]['initial']=float((z.detach()-ref).abs().max())
                loss=lossfn(z,packs['native'])
            (loss/min(4,len(rows)-(i//4)*4)).backward()
            losses[name].append(loss.detach())
        if (i+1)%4 and i+1<len(rows):
            continue
        rate=min(1.,(steps+1)/30)*(.05+.95*(1+math.cos(math.pi*max(0,steps-29)/max(1,n-30)))/2)
        norms=[]
        for name,head in arms.items():
            norms.append(nn.utils.clip_grad_norm_(head.parameters(),.1))
            if steps<2:
                receipt['arms'][name]['grad'+str(steps+1)]=float(norms[-1])
                if steps==1:
                    receipt['arms'][name]['active']=[k for k,p in head.named_parameters()
                                                    if p.grad is not None and p.grad.abs().max()>0]
            op=opts[name]
            op.param_groups[0]['lr']=(a.quality_lr if name.startswith('Q-') else a.lr)*rate
            op.step()
            op.zero_grad(set_to_none=True)
        assert torch.isfinite(torch.stack(norms)).all() and (steps or min(float(v) for v in norms)>0)
        steps+=1
        if steps in (1,5,10) or steps%50==0 or steps==n:
            print('step',steps,count,round(time.perf_counter()-t,1),
                  round(torch.cuda.max_memory_allocated()/2**20),[round(float(v[-1]),3) for v in losses.values()],flush=True)
    assert all(p.grad is None for p in model.parameters())
    for name,head in arms.items():
        path=folder/(name+'.pt')
        torch.save(head.state_dict(),path)
        receipt['arms'][name].update(sha256=sha(path.read_bytes()),loss=float(torch.stack(losses[name]).mean()))
    receipt.update(steps=steps,matched=count,seconds=time.perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (folder/'train.json').write_bytes(encode(receipt))
    print('trained',steps,count,flush=True)


def restore(folder,ops,tap):
    info=json.loads((folder/'train.json').read_bytes())
    arms=build(info['arms'],ops,tap,info['init'])
    for name,module in arms.items():
        path=folder/(name+'.pt')
        assert sha(path.read_bytes())==info['arms'][name]['sha256']
        module.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        module.requires_grad_(False).eval()
    return arms


def choices(prob,qs,weights):
    result={'orig':prob}
    if len(qs)>1:
        qs['avg']=torch.stack(list(qs.values())).mean(0)
    for name,quality_score in qs.items():
        for alpha in weights:
            v=prob.clone()
            v[:,0]=(1-alpha)*prob[:,0]+alpha*quality_score
            result[f'{name}{round(100*alpha)}']=v
    return result


def codebook(prob):
    indices=prob.flatten().argsort(descending=True,stable=True)[:100]
    rank=(indices%2==0).nonzero().flatten()
    ids=indices[rank]//2
    return ids.tolist(),(rank+1).tolist(),prob[ids,0].tolist()


def emit(out,iid,code,rles):
    ids,ranks,scores=code
    obj=dict(image_id=iid,raw_query_count=164,native_count=100,unmapped_slot1_count=100-len(ids),
             native_ranks=ranks,coco=[dict(image_id=iid,category_id=1,score=s,segmentation=rles[q])
                                     for q,s in zip(ids,scores,strict=True)])
    with (out/STOCK).open('ab') as f:
        f.write(encode(obj))


@torch.no_grad()
def evaluate(a,folder,model,prep,tap,ops):
    heads=restore(folder,ops,tap)
    dest=folder/a.split
    dest.mkdir(parents=True)
    t=time.perf_counter()
    info=dict(seed=a.seed,split=a.split,arms={},checks={})
    cache=[]
    for i,(row,im) in enumerate(images(a,a.split),1):
        batch=prep(im)
        raw=model(batch)
        rgb=rgb_from(batch)
        qs={k[2:]:quality(v,tap,raw,rgb)[0].sigmoid() for k,v in heads.items() if k.startswith('Q-')}
        cache.append(dict(image_id=row['image_id'],scores={k:v.tolist() for k,v in qs.items()},
                          original=raw['pred_logits'][0,:,0].sigmoid().tolist(),
                          ship_queries=codebook(raw['pred_logits'][0].sigmoid())[0]))
        variants=choices(raw['pred_logits'][0].sigmoid(),qs,a.weights)
        assert all(torch.isfinite(v).all() for v in variants.values())
        codes={name:codebook(p) for name,p in variants.items()}
        for name in ['base']+[k for k in heads if not k.startswith('Q-')]:
            selected={k:v for k,v in codes.items() if k=='orig' or name in a.mix or
                      (k.startswith('avg') and k.endswith('50'))}
            ids=sorted(set(q for v in selected.values() for q in v[0]))
            ix=torch.tensor(ids,device='cuda')
            z=raw['pred_masks'][:,ix] if name=='base' else mask(heads[name],tap,rgb,ix)
            assert torch.isfinite(z).all()
            if i==1 and name!='base':
                full=mask(heads[name],tap,rgb,slice(None))
                info['checks'][name]=float((full[:,ix]-z).abs().max())
                del full
            assert im.size==((800,800) if a.split=='dev' else (512,512))
            encoded=_raster(z[0]) if a.split=='dev' else native_raster(z[0],im.size[::-1])
            rles=dict(zip(ids,encoded,strict=True))
            for k,v in selected.items():
                label=name if k=='orig' else name+'_'+k
                if i==1:
                    (dest/label).mkdir()
                    info['arms'][label]=dict(detections=0)
                emit(dest/label,row['image_id'],v,rles)
                info['arms'][label]['detections']+=len(v[0])
        if i%100==0 or i==1:
            print('eval',i,round(time.perf_counter()-t,1),flush=True)
        if i==a.eval_limit:
            break
    assert i==min(a.eval_limit,705 if a.split=='dev' else 74)
    for label,v in info['arms'].items():
        v['sha256']=sha((dest/label/STOCK).read_bytes())
    info.update(seconds=time.perf_counter()-t,images=i)
    values=encode(cache)
    (dest/'quality_PRIVATE.json').write_bytes(values)
    info['quality_sha256']=sha(values)
    (dest/'export.json').write_bytes(encode(info))
    print('exported',i,len(info['arms']),info['checks'],flush=True)


if __name__=='__main__':
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--group',required=True)
    p.add_argument('--task',choices=['train','eval','both'],default='both')
    p.add_argument('--limit',type=int,default=2937)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--quality-lr',type=float,default=.001)
    p.add_argument('--arms',nargs='+',default='last gray lie shuffle ps bypass Q-plain Q-lie Q-shuffle'.split())
    p.add_argument('--mix',nargs='+',default=['base','last','lie'])
    p.add_argument('--weights',nargs='+',type=float,default=[.25,.5])
    p.add_argument('--split',choices=['dev','rsdd'],default='dev')
    p.add_argument('--eval-limit',type=int,default=705)
    p.add_argument('--init',type=int,default=5217)
    a=p.parse_args()
    model,prep=load(a)
    tap=OutputTap(model)
    ops=modules(a.source)
    folder=a.work/str(a.seed)/a.group
    if a.task!='eval':
        train(a,folder,model,prep,tap,ops)
    if a.task!='train':
        evaluate(a,folder,model,prep,tap,ops)
    tap.close()
