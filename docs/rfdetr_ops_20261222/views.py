"""RF-DETR multiview inference. Persist top ranked logits and fixed raw IDs locally."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/"rfdetr_geofield_20261221/real")]
from engine import torch, F, load, parser, images, native, json, encode, checked, sha, STOCK, emit, time, np
from train import Tap, branches
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

VIEWS = ["id","h","v","hv","t","th","tv","thv"]


def args_parser():
    p = parser()
    p.add_argument("--old",type=Path,required=True)
    return p


def view(x,name,undo=False):
    dims = [i for i,k in [(-2,"v"),(-1,"h")] if k in name]
    if not undo and "t" in name:
        x=x.transpose(-1,-2)
    if dims:
        x=x.flip(dims)
    if undo and "t" in name:
        x=x.transpose(-1,-2)
    return x.contiguous()


def view_boxes(box,name):
    box=box.clone()
    for k,i in [("h",0),("v",1)]:
        if k in name:
            box[:,i]=1-box[:,i]
    return box[:,[1,0,3,2]] if "t" in name else box


def previous(head,a):
    last=branches(head,["last"])["last"]
    folder=a.old/str(a.seed)/"train"
    ref=json.loads((folder/"train.json").read_bytes())["arms"]["last"]
    checked(folder/"last.pt",ref["state_sha256"])
    last.load_state_dict(torch.load(folder/"last.pt",map_location="cpu",weights_only=True),strict=True)
    return last.requires_grad_(False).eval()


@torch.no_grad()
def main(a):
    model,prep=load(a)
    seg=model.segmentation_head
    last=previous(seg,a)
    tap=Tap(seg)
    root=a.work/str(a.seed)
    report={}
    for v in a.views:
        split=root/"views"/v
        split.mkdir(parents=True)
        if v=="id":
            out=root/"dev/last"
            (out/"RAW_LOGITS").mkdir(parents=True)
        t=time.perf_counter()
        mapped=0
        for i,(row,im) in enumerate(images(a,"dev"),1):
            batch=prep(im)
            if v!="id":
                batch.tensors=view(batch.tensors,v)
            raw=model(batch)
            logits=tap.logits("last",last)
            if v=="id":
                emit(out,raw,row,(800,800),i,logits,True)
            ids,ranks,_=native(raw)
            mapped+=len(ids)
            ix=ids[:a.top]
            boxes=view_boxes(raw["pred_boxes"][0,ix],v)
            masks=view(torch.stack([raw["pred_masks"][0,ix],logits[0,ix]]),v,True)
            assert torch.isfinite(masks).all()
            np.savez(split/f"{i:03}.npz",image_id=row["image_id"],keys=np.array(ix),ranks=ranks[:a.top],
                     scores=raw["pred_logits"][0,ix,0].sigmoid().cpu().numpy(),
                     boxes=boxes.cpu().numpy(),masks=masks.half().cpu().numpy())
            if i%150==0 or i==1:
                print(a.seed,v,i,round(time.perf_counter()-t,2),flush=True)
        assert i==705
        receipt=dict(view=v,seed=a.seed,images=i,mapped=mapped,top=a.top,seconds=time.perf_counter()-t)
        if v=="id":
            d=sha((out/STOCK).read_bytes())
            assert d==sha((a.old/str(a.seed)/"dev/last"/STOCK).read_bytes())
            receipt["last_stock_exact"]=d
            (out/"closed.json").write_bytes(encode(receipt))
        (split/"view.json").write_bytes(encode(receipt))
        report[v]=receipt
        print(receipt,flush=True)
    tap.close()


if __name__=="__main__":
    p=args_parser()
    p.add_argument("--views",nargs="+",choices=VIEWS,default=VIEWS)
    p.add_argument("--top",type=int,default=24)
    main(p.parse_args())
