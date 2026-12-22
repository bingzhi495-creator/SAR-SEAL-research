"""Paired inference across input resolutions. Rebuild val resizing from original RGB."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from views import (args_parser, previous, torch, load, images, native, json, encode, sha, STOCK,
                   emit, time, Tap,nested_tensor_from_tensor_list)
from engine import make_coco_transforms_square_div_64


@torch.no_grad()
def main(a):
    model,_=load(a)
    head=model.segmentation_head
    last=previous(head,a)
    tap=Tap(head)
    parent=a.work/str(a.seed)/a.group
    parent.mkdir(parents=True)
    results={}
    start=time.perf_counter()
    for size in a.sizes:
        assert size%48==0
        tr=make_coco_transforms_square_div_64("val",size,multi_scale=False,expanded_scales=False,
            skip_random_resize=True,patch_size=12,num_windows=2,aug_config=None,scale_jitter=False,
            gpu_postprocess=False)
        base=parent/("base"+str(size))
        tuned=parent/("last"+str(size))
        base.mkdir()
        tuned.mkdir()
        if a.capture:
            (tuned/"RAW_LOGITS").mkdir()
        total=0
        for i,(row,im) in enumerate(images(a,"dev"),1):
            x,_=tr(im,None)
            assert x.shape==(3,size,size)
            batch=nested_tensor_from_tensor_list([x],block_size=24).to("cuda")
            raw=model(batch)
            logits=tap.logits("last",last)
            assert logits.shape==raw["pred_masks"].shape==(1,164,size//4,size//4)
            total+=len(native(raw)[0])
            emit(base,raw,row,(800,800),i,raw["pred_masks"],False)
            emit(tuned,raw,row,(800,800),i,logits,a.capture)
            if i%200==0 or i==1:
                print(size,i,total,round(time.perf_counter()-start,2),flush=True)
            if i==a.limit:
                break
        for folder in [base,tuned]:
            results[folder.name]=dict(queries=total,images=i,sha256=sha((folder/STOCK).read_bytes()))
            if size==576 and i==705:
                ref=a.old/str(a.seed)/"dev"/folder.name[:-3]/STOCK
                assert results[folder.name]["sha256"]==sha(ref.read_bytes())
        print(size,i,total,flush=True)
    tap.close()
    (parent/"export.json").write_bytes(encode(dict(seed=a.seed,seconds=time.perf_counter()-start,results=results)))


if __name__=="__main__":
    p=args_parser()
    p.add_argument("--group",default="scale")
    p.add_argument("--sizes",nargs="+",type=int,default=[480,672,768,864])
    p.add_argument("--limit",type=int,default=705)
    p.add_argument("--capture",action="store_true")
    main(p.parse_args())
