"""Fit RF-DETR confidence and MaskIoU alternatives on fixed FIT queries.
No changes to boxes or native candidate selection. Train on FIT, never on DEV.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from views import args_parser, torch, F, load, images, native, json, encode, sha, STOCK, time, np
from train import fit_rows, sample, ORDER
from torch import nn
from copy import deepcopy


@torch.no_grad()
def extract(model, prep, a, out):
    # Hook the classifier itself so that the last-layer inputs have exactly
    # the same normalization as in the detector.
    buf=[]
    hook=model.class_embed.register_forward_hook(lambda m,x,y:buf.append(x[0][-1,0]))
    db,rows=fit_rows(a.root)
    info={}
    for split in ["fit","dev"]:
        groups=[]
        start=time.perf_counter()
        seq=((r,sample(a.root,db,r)[0]) for r in rows[:a.limit]) if split=="fit" else images(a,"dev")
        for i,(row,im) in enumerate(seq,1):
            buf.clear()
            raw=model(prep(im))
            assert len(buf)==1 and buf[0].shape==(164,256)
            ids,ranks,_=native(raw)
            ix=ids[:32]
            x=buf[0][ix]
            orig=raw["pred_logits"][0,ix,0]
            assert torch.allclose(model.class_embed.forward(x)[:,0],orig,rtol=1e-4,atol=1e-4)
            mask=raw["pred_masks"][0,ix]
            p=mask.sigmoid()
            fg=(p>.5).float()
            area=fg.sum((1,2)).clamp_min(1)
            mean=p.mean((1,2))
            peak=p.amax((1,2))
            box=raw["pred_boxes"][0,ix]
            sharp=(p*fg).sum((1,2))/area
            mass=p.sum((1,2))
            edge=p.diff(dim=1).abs().sum((1,2))+p.diff(dim=2).abs().sum((1,2))
            g=torch.stack([mean,peak,area.log(),sharp,mass.log(),edge/area,
                           p.flatten(1).std(1),box[:,2],box[:,3],orig],1)
            feats=torch.cat((x,g),1).cpu().numpy()
            group=dict(iid=row["image_id"],features=feats,ranks=ranks[:len(ix)])
            if split=="fit":
                gt=torch.tensor(np.stack([db.annToMask(a) for a in db.imgToAnns[row["image_id"]]]),
                                dtype=torch.float32,device="cuda").flatten(1)
                pred=(F.interpolate(mask[:,None],size=(800,800),mode="bilinear",align_corners=False)>0).float().flatten(1)
                intersection=pred @ gt.T
                iou=(intersection/(pred.sum(1)[:,None]+gt.sum(1)-intersection).clamp_min(1)).cpu().numpy()
                # Unmatched duplicates may have high best IoU but do not score twice.
                labels=np.zeros((len(ix),10),np.float32)
                free=np.ones((10,len(gt)),bool)
                levels=np.linspace(.5,.95,10)
                for j,row_iou in enumerate(iou):
                    values=row_iou[None,:]*free
                    hits=np.where(values.max(1)>=levels)[0]
                    free[hits,values.argmax(1)[hits]]=False
                    labels[j,hits]=1
                group["targets"]=np.stack((iou.max(1),labels.mean(1),labels[:,0]),1)
            groups.append(group)
            if i%300==0 or i==1:
                print(split,i,round(time.perf_counter()-start,2),flush=True)
        assert len(groups)==(a.limit if split=="fit" else 705)
        info[split]=groups
    hook.remove()
    return info


def fit(classifier,data,folder):
    torch.manual_seed(ORDER)
    x=torch.from_numpy(np.concatenate([u["features"] for u in data["fit"]])).cuda()
    y=torch.from_numpy(np.concatenate([u["targets"] for u in data["fit"]])).cuda()
    z=torch.from_numpy(np.concatenate([u["features"] for u in data["dev"]])).cuda()
    assert torch.isfinite(x).all() and torch.isfinite(z).all() and y.shape==(len(x),3)
    stats=x[:,256:].mean(0),x[:,256:].std(0).clamp_min(1e-5)
    def scale(inp):
        return torch.cat([inp[:,:256],((inp[:,256:]-stats[0])/stats[1]).clamp(-8,8)],1)
    logits=z[:,-1].clone()
    x,z=scale(x),scale(z)
    scores={}
    runs={}
    # maskiou mirrors carrier/maskiou_head.py with a reduced hidden width.
    for tag,d,t in [("cls50",256,2),("clsAP",256,1),("maskiou",258,0),
                    ("maskap",258,1),("rich",266,1),("stats",10,1)]:
        if tag.startswith("cls"):
            head=deepcopy(classifier).requires_grad_(True)
            # Use only ship logit. The spare channel never enters this objective.
        else:
            head=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1)).cuda()
        opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001)
        ins=x[:,-10:] if d==10 else x[:,:d]
        val=z[:,-10:] if d==10 else z[:,:d]
        torch.manual_seed(ORDER)
        for epoch in range(6):
            losses=[]
            for ids in torch.randperm(len(x),device="cuda").split(512):
                out=head(ins[ids])[:,0]
                loss=F.binary_cross_entropy_with_logits(out,y[ids,t])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
        path=folder/(tag+".pt")
        torch.save(dict(head=head.state_dict(),stats=stats),path)
        runs[tag]=dict(input_dim=d,target=t,loss=float(torch.stack(losses).mean()),digest=sha(path.read_bytes()))
        with torch.no_grad():
            scores[tag]=head(val)[:,0].sigmoid().cpu().numpy()
        print(tag,runs[tag]["loss"],flush=True)
    scores["orig"]=logits.sigmoid().cpu().numpy()
    np.savez(folder/"scores_PRIVATE.npz",**scores)
    return scores,runs


def export(a,folder,dev,scores):
    stock=a.old/str(a.seed)/"dev/base"/STOCK
    offset=0
    tags={}
    for k in scores:
        if k=="orig":
            continue
        for alpha in (.3,.6):
            name=k+str(round(alpha*100))
            tags[name]=(k,alpha)
            (folder/"dev"/name).mkdir(parents=True)
    for u,line in zip(dev,stock.read_bytes().splitlines(),strict=True):
        obj=json.loads(line)
        n=len(u["ranks"])
        assert obj["image_id"]==u["iid"] and obj["native_ranks"][:n]==u["ranks"]
        ref=obj["coco"]
        old=[r["score"] for r in ref[:n]]
        assert np.allclose(old,scores["orig"][offset:offset+n],atol=1e-6)
        for name,(k,alpha) in tags.items():
            new=[dict(r,score=(1-alpha)*r["score"]+alpha*float(scores[k][offset+j]))
                 if j<n and r["score"]>=.03 else r for j,r in enumerate(ref)]
            new.sort(key=lambda r:-r["score"])
            with (folder/"dev"/name/STOCK).open("ab") as f:
                f.write(encode(dict(image_id=u["iid"],native_ranks=list(range(1,len(ref)+1)),coco=new)))
        offset+=n
    assert offset==len(scores["orig"])
    return {name:sha((folder/"dev"/name/STOCK).read_bytes()) for name in tags}


if __name__=="__main__":
    p=args_parser()
    p.add_argument("--limit",type=int,default=2937)
    p.add_argument("--group",default="det")
    a=p.parse_args()
    folder=a.work/str(a.seed)/a.group
    folder.mkdir(parents=True)
    model,prep=load(a)
    start=time.perf_counter()
    data=extract(model,prep,a,folder)
    scores,runs=fit(model.class_embed,data,folder)
    digests=export(a,folder,data["dev"],scores)
    report=dict(seed=a.seed,fit_images=a.limit,fit_queries=sum(len(v["ranks"]) for v in data["fit"]),
                images=705,runs=runs,predictions=digests,seconds=time.perf_counter()-start)
    (folder/"dev/export.json").write_bytes(encode(report))
    print("exported",len(digests),flush=True)
