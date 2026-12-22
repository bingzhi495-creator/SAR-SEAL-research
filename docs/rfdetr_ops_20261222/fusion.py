"""RF adaptation of carrier/mask_tta.py and ensemble_fuse.py.

Combine the inverse-transformed logits of the strongest 24 native ships per view.
Each box cluster admits at most one vote per view. A member is compared to the
seed, without using any GT. No labels are loaded.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from views import args_parser, VIEWS, torch, np, time, encode, sha, STOCK, json
from engine import raster, codec, manifest
from scipy.special import expit,logit
from collections import Counter

ARMS = {
    "base1": (1,0,"mean"), "last1": (1,1,"mean"),
    "last2": (2,1,"mean"), "last4": (4,1,"mean"),
    "base8": (8,0,"mean"), "last8": (8,1,"mean"),
    "last8seed": (8,1,"seed"), "last8max": (8,1,"max"),
    "last8prob": (8,1,"prob"), "last8clip": (8,1,"clip"),
    "last8blend": (8,1,"blend"),
    "base16": (16,0,"mean"), "last16": (16,1,"mean"),
    "last16prob":(16,1,"prob"), "last16clip":(16,1,"clip"), "last16blend":(16,1,"blend"),
    "last16seed":(16,1,"seed"), "last16max":(16,1,"max")
}


def partition(scores,boxes,group):
    # Association uses DETR box IoU on the original frame. Parameter-free.
    lo=boxes[:,:2]-boxes[:,2:]/2
    hi=boxes[:,:2]+boxes[:,2:]/2
    area=boxes[:,2:].prod(-1)
    order=scores.argsort(kind="stable")[::-1]
    used=np.zeros(len(scores),bool)
    parts=[]
    for j in order:
        if used[j]:
            continue
        inter=(np.minimum(hi[j],hi)-np.maximum(lo[j],lo)).clip(0).prod(-1)
        iou=inter/np.maximum(1.e-10,area+area[j]-inter)
        close=(iou>=.42)&~used
        close[j]=True
        members=np.flatnonzero(close)
        used[close]=True
        best=np.unique(group[members],return_index=True)[1]
        # Inputs are sorted by score within each view.
        chosen=members[best]
        parts.append((j,chosen))
    return parts


def pool(inputs,count):
    slots=inputs[:count]
    scores,boxes=[np.concatenate([v[k] for v in slots]) for k in ("scores","boxes")]
    masks=np.concatenate([v["masks"] for v in slots],axis=1)
    group=np.repeat(np.arange(count),[len(v["scores"]) for v in slots])
    if count==1:
        return [(float(s),float(s),b,j,np.array([j]),np.ones(1,np.float32)) for j,(s,b) in
                enumerate(zip(scores,boxes))],masks
    out=[]
    for j,chosen in partition(scores,boxes,group):
        selected=scores[chosen]
        good=selected>=max(.0001,.15*float(scores[j]))
        if good.any():
            chosen,selected=chosen[good],selected[good]
        weights=selected/selected.sum()
        score=float(np.average(selected,weights=weights)*(len(chosen)/count)**.5)
        box=(boxes[chosen]*weights[:,None]).sum(0)
        out.append((score,float(scores[j]),box,j,chosen,weights))
    return out,masks


def combine(group,variant,mode):
    rows,masks=group
    key=int(mode=="max")
    ranked=sorted(rows,key=lambda r:-r[key])[:40]
    logits=[]
    for score,peak,box,j,ids,w in ranked:
        if mode=="seed" or len(ids)==1:
            z=masks[variant,j].astype(np.float32)
        else:
            x=masks[variant,ids].astype(np.float32)
            if mode=="blend":
                x=.5*(x+masks[0,ids].astype(np.float32))
            if mode=="clip":
                x=x.clip(-4,4)
            if mode=="prob":
                z=logit(np.einsum("n,nhw->hw",w,expit(x)).clip(1.e-6,1-1.e-6))
            else:
                z=np.einsum("n,nhw->hw",w,x)
        logits.append(z)
    return [r[key] for r in ranked],[r[2].tolist() for r in ranked],np.stack(logits)


def write_arm(dest,i,row,scores,boxes,planes,keep_logits):
    assert np.isfinite(planes).all()
    rles=raster(torch.from_numpy(planes).cuda(), (800,800))
    iid=row["image_id"]
    ranks=list(range(1,len(scores)+1))
    preds=[dict(image_id=iid,category_id=1,score=s,segmentation=r) for s,r in zip(scores,rles,strict=True)]
    with (dest/STOCK).open("ab") as f:
        f.write(encode(dict(image_id=iid,native_ranks=ranks,coco=preds)))
    if keep_logits:
        area=codec.area(rles)
        keep=np.flatnonzero((area>=32)&(area<1024)).tolist()
        part=planes[keep]
        filename=f"RAW_LOGITS/{i:03}.npy"
        np.save(dest/filename,part,allow_pickle=False)
        b=(dest/filename).read_bytes()
        desc=dict(relative_path=filename,bytes=len(b),sha256=sha(b),shape=list(part.shape),
                  candidates=[dict(query_id=k,logit_row=n,native_rank=k+1,score=scores[k],predicted_area=int(area[k]))
                              for n,k in enumerate(keep)])
        data=dict(image_id=iid,native_ids=list(range(len(scores))),native_ranks=ranks,ship_scores=scores,
            raw_boxes_cxcywh=boxes,all_rles=rles,logit_capture=desc,native_basename=Path(row["member"]).name,
            image_content_sha256=row["decoded_rgb_sha256"],encoded_sha256=row["encoded_sha256"])
        with (dest/"QUERIES_PRIVATE.jsonl").open("ab") as f:
            f.write(encode(data))


def main(a):
    torch.set_num_threads(1)
    root=a.work/"vote"/a.tag
    roster=manifest(a.root,"dev")
    paths=[a.work/str(seed)/"views"/name for seed in (a.seed,10405-a.seed) for name in VIEWS]
    maxviews=max(ARMS[k][0] for k in a.arms)
    for source in paths[:maxviews]:
        info=json.loads((source/"view.json").read_bytes())
        assert info["top"]==24 and info["images"]==705
    for k in a.arms:
        (root/k).mkdir(parents=True)
        if k in a.capture:
            (root/k/"RAW_LOGITS").mkdir()
    t=time.perf_counter()
    totals=Counter()
    for i,row in enumerate(roster,1):
        views=[]
        for source in paths[:maxviews]:
            with np.load(source/f"{i:03}.npz",allow_pickle=False) as data:
                assert int(data["image_id"])==row["image_id"]
                views.append({k:data[k] for k in ("scores","boxes","masks")})
        pools={}
        for k in a.arms:
            n,l,kind=ARMS[k]
            if n not in pools:
                pools[n]=pool(views,n)
            s,b,z=combine(pools[n],l,kind)
            totals[k]+=len(s)
            write_arm(root/k,i,row,s,b,z,k in a.capture)
        if i%100==0 or i==1:
            print(i,round(time.perf_counter()-t,2),flush=True)
    info=dict(images=i,first_detector=a.seed,seconds=time.perf_counter()-t,counts=dict(totals),
              variants={k:ARMS[k] for k in a.arms},captures=a.capture,
              digests={k:sha((root/k/STOCK).read_bytes()) for k in a.arms})
    (root/"vote.json").write_bytes(encode(info))
    print(info["counts"],flush=True)


if __name__=="__main__":
    p=args_parser()
    p.add_argument("--tag",required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--capture",nargs="*",default=[])
    main(p.parse_args())
