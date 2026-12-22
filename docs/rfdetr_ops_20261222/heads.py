"""Common frozen RF-DETR endpoint for paired sampling, query, spatial and operator trials."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from views import (args_parser, previous, torch, F, load, images, native, json, encode, sha, STOCK,
                   emit, time, np, Tap)
from train import (fit_rows, sample, HungarianMatcher, sigmoid_ce_loss, dice_loss, point_sample,
                   calculate_uncertainty, get_uncertain_point_coords_with_randomness, ORDER)
from torch import nn
import math
from copy import deepcopy
from hashlib import sha256


HEADS=["last_std","last_native","last_roi","last_edge","two_roi","proj_roi","query_roi",
       "lastproj_roi","lastquery_roi","last_soft","last_band"]


class Features(Tap):
    def __init__(self,head):
        super().__init__(head)
        self.handles += (head.blocks[-2].register_forward_pre_hook(self.early),)

    def early(self,m,x):
        self.early_x=x[0]

    def query(self,m,x,y):
        if self.waiting:
            self.q_before=x[0]
        super().query(m,x,y)


class Variant(nn.Module):
    def __init__(self,head,tag):
        super().__init__()
        kind,self.scheme=tag.rsplit("_",1)
        self.kind=kind
        if kind in ("last","lastproj","lastquery","two") or kind.startswith("joint-"):
            self.last=deepcopy(head.blocks[-1]).requires_grad_(True)
        if kind=="two":
            self.third=deepcopy(head.blocks[-2]).requires_grad_(True)
        if kind in ("lastproj","proj"):
            self.proj=deepcopy(head.spatial_features_proj).requires_grad_(True)
        if kind in ("lastquery","query"):
            self.query=deepcopy(head.query_features_proj).requires_grad_(True)
        if kind.startswith(("op-","pre-","joint-","post-")):
            from operators import build
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(5202)
                self.extra=build(kind.split("-",1)[1],head)
        assert self.scheme in ("std","native","roi","soft","edge","band")

    def forward(self,tap,boxes,rgb,ix):
        q=tap.q[:,ix] if not hasattr(self,"query") else self.query(tap.q_before[:,ix])
        x=tap.after
        delta=None
        if hasattr(self,"last"):
            x=self.last(self.third(tap.early_x) if hasattr(self,"third") else tap.before)
        if hasattr(self,"extra"):
            if self.kind.startswith("pre-"):
                x=tap.head.blocks[-1].forward(self.extra(tap.before,q,boxes[:,ix],rgb))
            elif self.kind.startswith("post-"):
                x=self.extra(tap.head.spatial_features_proj(x),q,boxes[:,ix],rgb)
            elif getattr(self.extra,"is_logit",False):
                delta=self.extra(x,q,boxes[:,ix],rgb)
            else:
                x=self.extra(x,q,boxes[:,ix],rgb)
        if not self.kind.startswith("post-"):
            x=getattr(self,"proj",tap.head.spatial_features_proj)(x)
        z=torch.einsum("bchw,bnc->bnhw",x,q)+tap.head.bias
        return z if delta is None else z+delta


def rgb_from(batch):
    x=batch.tensors
    return (x*x.new_tensor([.229,.224,.225])[None,:,None,None]+
            x.new_tensor([.485,.456,.406])[None,:,None,None]).clamp_(0,1)


def native_gt(db,iid):
    target=torch.from_numpy(np.stack([db.annToMask(a) for a in db.imgToAnns[iid]]))[:,None].float()
    valid=torch.ones(len(target),dtype=torch.bool)
    for mode in ["nearest-exact","nearest"]:
        valid &= F.interpolate(target,size=(576,576),mode=mode).flatten(1).any(1)
    return target[valid].cuda()


@torch.no_grad()
def point_sets(pred,target,indices,mask,schemes,random):
    ids,tid=(v.cuda() for v in indices[0])
    assert len(ids)==len(target["boxes"])==len(mask) and len(ids)>0
    truth=mask[tid]
    ref=pred["pred_masks"][0,ids,None]
    u=get_uncertain_point_coords_with_randomness(ref,calculate_uncertainty,1296,3,.75)
    # Draw proposals on the original pixel-center grid, with margin around the instance.
    b=target["boxes"][tid]
    rand=torch.rand((len(ids),2592,2),device="cuda",generator=random)
    crop=b[:,None,:2]+(rand-.5)*(1.3*b[:,None,2:]+8/800)
    crop=((crop*800).floor().clamp(0,799)+.5)/800
    imp=point_sample(ref,crop,align_corners=False)[:,0].abs()
    near=crop.gather(1,imp.topk(648,largest=False).indices[...,None].expand(-1,-1,2))
    roi=torch.cat((crop[:,:648],u[:,:648]),1)
    edge=torch.cat((near,crop[:,-324:],u[:,:324]),1)
    packs={}
    for scheme in schemes:
        coords={"std":u,"native":u,"roi":roi,"edge":edge,"soft":roi,"band":roi}[scheme]
        masks=target["masks"][tid,None].float() if scheme=="std" else truth
        gt=point_sample(masks,coords,align_corners=False,mode="bilinear" if scheme=="soft" else "nearest")[:,0]
        w=None
        if scheme=="band":
            # Adapt the old SAR boundary-band supervision to the same sampled points.
            high=F.max_pool2d(truth,5,1,2)
            low=-F.max_pool2d(-truth,5,1,2)
            w=1+2*point_sample(high-low,coords,mode="nearest",align_corners=False)[:,0]
        packs[scheme]=(coords,gt,w)
    return ids,packs


def lossfn(z,pack):
    xy,gt,w=pack
    logits=point_sample(z[0,:,None],xy,align_corners=False)[:,0]
    if w is None:
        return 5*(sigmoid_ce_loss(logits,gt,len(gt))+dice_loss(logits,gt,len(gt)))
    ce=F.binary_cross_entropy_with_logits(logits,gt,reduction="none")
    return 5*((ce*w).sum()/w.sum()+dice_loss(logits,gt,len(gt)))


def train(a):
    base=a.work/str(a.seed)/a.group
    base.mkdir(parents=True)
    model,prep=load(a)
    head=model.segmentation_head
    arms={n:Variant(head,n).cuda().train() for n in a.arms}
    assert all(not p.requires_grad for p in model.parameters())
    tap=Features(head)
    matcher=HungarianMatcher(cost_class=2,cost_bbox=5,cost_giou=2,cost_mask_ce=5,cost_mask_dice=5,mask_point_sample_ratio=16)
    db,rows=fit_rows(a.root)
    rows=rows[:a.limit]
    opts={}
    states={}
    for key,m in arms.items():
        ps=[p for p in m.parameters() if p.requires_grad]
        opts[key]=torch.optim.AdamW(ps,lr=a.lr,weight_decay=.0001)
        states[key]=dict(trainable=sum(v.numel() for v in ps),scheme=m.scheme)
    print("begin",states,flush=True)
    torch.manual_seed(ORDER)
    random=torch.Generator(device="cuda").manual_seed(ORDER)
    n=math.ceil(len(rows)/4)
    t=time.perf_counter()
    count=steps=0
    losses={k:[] for k in arms}
    for i,r in enumerate(rows):
        image,target=sample(a.root,db,r)
        assert target is not None
        with torch.no_grad():
            batch=prep(image)
            pred=model(batch)
            rgb=rgb_from(batch)
            indices=matcher(pred,[target],group_detr=1)
            ids,packs=point_sets(pred,target,indices,native_gt(db,r["image_id"]),
                                 set(m.scheme for m in arms.values()),random)
            count+=len(ids)
        for key,m in arms.items():
            z=m(tap,pred["pred_boxes"],rgb,ids)
            if i==0:
                states[key]["initial_max_mask_diff"]=float((z-pred["pred_masks"][:,ids]).detach().abs().max())
            loss=lossfn(z,packs[m.scheme])
            (loss/min(4,len(rows)-(i//4)*4)).backward()
            losses[key].append(loss.detach())
        if (i+1)%4 and i+1!=len(rows):
            continue
        lr=a.lr*min(1,(steps+1)/30)*(.05+.95*(1+math.cos(math.pi*max(0,steps-29)/max(1,n-30)))/2)
        for key,m in arms.items():
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),.1,error_if_nonfinite=True)
            if steps in [0,2]:
                states[key][f"grad_norm_{steps+1}"]=float(norm)
            opt=opts[key]
            opt.param_groups[0]["lr"]=lr
            opt.step()
            opt.zero_grad(set_to_none=True)
        steps+=1
        if steps in (1,3,10,n) or steps%50==0:
            print("step",steps,i+1,count,round(time.perf_counter()-t,2),
                  [round(float(torch.stack(x[-4:]).mean()),5) for x in losses.values()],flush=True)
    assert not any(p.grad is not None for p in model.parameters())
    tap.close()
    for k,m in arms.items():
        path=base/(k+".pt")
        torch.save(m.state_dict(),path)
        states[k].update(sha256=sha(path.read_bytes()),loss_mean=float(torch.stack(losses[k]).mean()))
    receipt=dict(seed=a.seed,steps=steps,images=len(rows),matched=count,seconds=time.perf_counter()-t,lr=a.lr,
                 order=sha(encode([r["image_id"] for r in rows])),arms=states,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (base/"train.json").write_bytes(encode(receipt))
    print("closed",steps,count,flush=True)


def restore(a,head):
    folder=a.work/str(a.seed)/a.group
    ref=json.loads((folder/"train.json").read_bytes())
    assert ref["seed"]==a.seed
    arms={}
    for k,row in ref["arms"].items():
        if a.select and k not in a.select:
            continue
        v=Variant(head,k).cuda().eval()
        path=folder/(k+".pt")
        assert sha(path.read_bytes())==row["sha256"]
        v.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        arms[k]=v.requires_grad_(False)
    assert arms
    return arms


@torch.no_grad()
def evaluate(a):
    model,prep=load(a)
    head=model.segmentation_head
    arms=restore(a,head)
    tap=Features(head)
    folder=a.work/str(a.seed)/a.group/a.split
    if a.split=="rsdd":
        torch.backends.cuda.matmul.allow_tf32=True
    for k in arms:
        (folder/k).mkdir(parents=True)
        if k in a.capture:
            (folder/k/"RAW_LOGITS").mkdir()
    start=time.perf_counter()
    total=0
    for i,(row,im) in enumerate(images(a,a.split),1):
        batch=prep(im)
        raw=model(batch)
        rgb=rgb_from(batch)
        total+=len(native(raw)[0])
        for k,m in arms.items():
            masks=m(tap,raw["pred_boxes"],rgb,slice(None))
            emit(folder/k,raw,row,im.size[::-1],i,masks,k in a.capture)
        if i%100==0 or i==1:
            print("eval",a.split,i,total,round(time.perf_counter()-start,2),flush=True)
        if i==a.eval_limit:
            break
    tap.close()
    if a.eval_limit>=705:
        assert total=={("dev",5202):67386,("dev",5203):64859,("rsdd",5202):7346,("rsdd",5203):7128}[a.split,a.seed]
    receipt=dict(seed=a.seed,split=a.split,mapped=total,images=i,seconds=time.perf_counter()-start,
                 predictions={k:sha((folder/k/STOCK).read_bytes()) for k in arms})
    (folder/("export"+a.suffix+".json")).write_bytes(encode(receipt))
    print("exported",i,total,flush=True)


if __name__=="__main__":
    p=args_parser()
    p.add_argument("--arms",nargs="+",default=HEADS)
    p.add_argument("--select",nargs="*")
    p.add_argument("--group",required=True)
    p.add_argument("--task",choices=["train","eval"],required=True)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--limit",type=int,default=2937)
    p.add_argument("--eval-limit",type=int,default=705)
    p.add_argument("--split",choices=["dev","rsdd"],default="dev")
    p.add_argument("--capture",nargs="*",default=[])
    p.add_argument("--suffix",default="")
    a=p.parse_args()
    (train if a.task=="train" else evaluate)(a)
