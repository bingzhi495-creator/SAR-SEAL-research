"""Export selected full-query masks from closed, separately trained head branches."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from heads import args_parser, Features, restore, load, images, rgb_from, native, emit, time, sha, json, encode, STOCK, torch


@torch.no_grad()
def main(a):
    model,prep=load(a)
    head=model.segmentation_head
    outputs={}
    digests={}
    for line in a.sources:
        a.group,names=line.split("/")
        a.select=names.split(",")
        ref=a.work/str(a.seed)/a.group/"dev/export.json"
        original=json.loads(ref.read_bytes())
        assert original["images"]==705 and original["seed"]==a.seed
        branches=restore(a,head)
        assert set(branches)==set(a.select)
        for k,branch in branches.items():
            assert k not in outputs
            outputs[k]=branch
            digests[k]=original["predictions"][k]
    tap=Features(head)
    folder=a.work/str(a.seed)/a.tag
    names=list(outputs)
    if a.mix:
        assert {"op-oaem_roi","last_native"}<=outputs.keys()
        names+=["mean_native_oaem","chain_native_oaem"]
    for k in names:
        (folder/k/"RAW_LOGITS").mkdir(parents=True)
    t=time.perf_counter()
    total=0
    for i,(row,im) in enumerate(images(a,"dev"),1):
        batch=prep(im)
        raw=model(batch)
        rgb=rgb_from(batch)
        boxes=raw["pred_boxes"]
        total+=len(native(raw)[0])
        masks={k:b(tap,boxes,rgb,slice(None)) for k,b in outputs.items()}
        if a.mix:
            masks["mean_native_oaem"]=(masks["last_native"]+masks["op-oaem_roi"])*.5
            x=outputs["last_native"].last(tap.before)
            x=outputs["op-oaem_roi"].extra(x,tap.q,boxes,rgb)
            masks["chain_native_oaem"]=torch.einsum("bchw,bnc->bnhw",head.spatial_features_proj(x),tap.q)+head.bias
        for name,value in masks.items():
            emit(folder/name,raw,row,(800,800),i,value,True)
        if i%200==0 or i==1:
            print(i,total,round(time.perf_counter()-t,2),flush=True)
    tap.close()
    results={k:sha((folder/k/STOCK).read_bytes()) for k in names}
    assert all(results[k]==expected for k,expected in digests.items())
    assert total=={5202:67386,5203:64859}[a.seed] and i==705
    (folder/"export.json").write_bytes(encode(dict(seed=a.seed,sources=a.sources,images=i,
        mapped=total,seconds=time.perf_counter()-t,predictions=results)))
    print("closed",i,total,flush=True)


if __name__=="__main__":
    p=args_parser()
    p.add_argument("--tag",default="follow")
    p.add_argument("--sources",nargs="+",default=["heads/last_native","ops/op-oaem_roi"])
    p.add_argument("--mix",action="store_true")
    main(p.parse_args())
