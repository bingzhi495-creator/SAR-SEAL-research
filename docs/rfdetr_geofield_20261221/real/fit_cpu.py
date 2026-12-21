"""Parallel CPU-only replay for FIT109. Split detector and adapter at block 4."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import (PINS, STOCK, LAYOUT, checked, emit, encode, json, manifest, native,
                    parser, sha, time, torch, decode_pil_image_bytes, make_coco_transforms_square_div_64,
                    RFDETRSegNanoConfig, SegmentationTrainConfig, build_model_from_config,
                    replace, MODEL_DEFAULTS, yaml, nested_tensor_from_tensor_list)
from train import Tap, branches


def setup(args):
    global cfg, model, transform, cache, root, tap, reference, op
    root = args.root
    cache = args.work/"5202"/"fit_cache"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    path, pin = PINS[5202]
    ck = torch.load(io.BytesIO(checked(root/path/"NATIVE_ACTUAL_PRIVATE/checkpoint_23.ckpt", pin)),
                    map_location="cpu", weights_only=True)
    cfg = RFDETRSegNanoConfig(**ck["model_config"])
    recipe = root/"github_release_20261011/research_round_20260925_global/configs/RFDETR_SEG_NANO_BASELINE_576_E100_20261107.yaml"
    params = yaml.safe_load(recipe.read_bytes())["model"]["train_config"]["init_args"]
    train = SegmentationTrainConfig(**dict(params, dataset_dir=str(args.work)))
    model = build_model_from_config(cfg,train,defaults=replace(MODEL_DEFAULTS,force_no_pretrain=True))
    weights = ck["callbacks"]["RFDETREMACallback"]["average_model_state_dict"]
    model.load_state_dict({k.removeprefix("module.model."):v for k,v in weights.items()
                           if k.startswith("module.model.")},strict=True)
    model.requires_grad_(False).eval()
    tap = Tap(model.segmentation_head)
    transform = make_coco_transforms_square_div_64("val",576,multi_scale=False,expanded_scales=False,
                skip_random_resize=True,patch_size=cfg.patch_size,num_windows=cfg.num_windows,
                aug_config=None,scale_jitter=train.scale_jitter,gpu_postprocess=False)
    reference = checked(args.fit_reference/STOCK,"eecbed34d336916d750a5487b19149d5e3302b5886b26b655457d0652f0db19b").splitlines()
    if args.task=="apply":
        folder = args.work/"5202/train"
        info = json.loads((folder/"train.json").read_bytes())
        assert info["images"]==2937 and info["checkpoint"]==pin
        op = branches(model.segmentation_head,["local"])["local"]
        raw = checked(folder/"local.pt",info["arms"]["local"]["state_sha256"])
        op.load_state_dict(torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True),strict=True)
        op.requires_grad_(False).eval()


@torch.no_grad()
def compute(job):
    i,row = job
    im, _ = decode_pil_image_bytes(checked(root/LAYOUT/row["native_basename"],row["encoded_sha256"]),draft_size=None)
    x, _ = transform(im,None)
    raw = model(nested_tensor_from_tensor_list([x],block_size=cfg.patch_size*cfg.num_windows))
    ids, ranks, scores = native(raw)
    ref = json.loads(reference[i-1])
    assert (row["image_id"], ranks, [scores[q] for q in ids]) == (
        ref["image_id"],ref["native_ranks"],[c["score"] for c in ref["coco"]])
    assert torch.equal(tap.logits("identity",torch.nn.Identity()),raw["pred_masks"])
    folder = cache/str(i)
    folder.mkdir()
    torch.save(dict(x=tap.after.clone(), q=tap.q.clone(), boxes=raw["pred_boxes"].clone(),
                    logits=raw["pred_logits"].clone(), image_id=row["image_id"]),folder/"features.pt")
    return sha((folder/"features.pt").read_bytes())


@torch.no_grad()
def apply(job):
    i,row,digest = job
    folder = cache/str(i)
    v = torch.load(io.BytesIO(checked(folder/"features.pt",digest)),map_location="cpu",weights_only=True)
    assert v["image_id"]==row["image_id"]
    tap.after, tap.q = v["x"],v["q"]
    raw = dict(pred_boxes=v["boxes"],pred_logits=v["logits"])
    (folder/"RAW_LOGITS").mkdir()
    b = emit(folder,raw,row,(800,800),i,tap.logits("local",op),True)
    return len(b["coco"])


def main():
    p=parser()
    p.add_argument("--fit-reference",type=Path,required=True)
    p.add_argument("--task",choices=["cache","apply"],required=True)
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    assert a.seed==5202
    rows = manifest(a.root,"fit")
    tmp=a.work/"5202/fit_cache"
    start=time.perf_counter()
    if a.task=="cache":
        tmp.mkdir()
        tasks=list(enumerate(rows,1))
    else:
        sums=json.loads((tmp/"features.json").read_bytes())
        tasks=[(i,row,h) for i,(row,h) in enumerate(zip(rows,sums,strict=True),1)]
    values=[]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=setup,initargs=(a,)) as pool:
        for i,value in enumerate(pool.map(compute if a.task=="cache" else apply,tasks),1):
            values.append(value)
            if i%10==0 or i in (1,109):
                print(a.task,i,round(time.perf_counter()-start,2),flush=True)
    assert len(values)==109
    if a.task=="cache":
        (tmp/"features.json").write_bytes(encode(values))
    else:
        out=a.work/"5202/fit/local"
        (out/"RAW_LOGITS").mkdir(parents=True)
        for filename in [STOCK,"QUERIES_PRIVATE.jsonl"]:
            with (out/filename).open("xb") as stream:
                for i in range(1,110):
                    stream.write((tmp/str(i)/filename).read_bytes())
        for i in range(1,110):
            rel=f"RAW_LOGITS/{i:03d}.npy"
            (out/rel).write_bytes((tmp/str(i)/rel).read_bytes())
        assert sum(values)==10488
        (out.parent/"export.json").write_bytes(encode(dict(images=109,mapped=sum(values),device="cpu",
              predictions=sha((out/STOCK).read_bytes()),queries=sha((out/"QUERIES_PRIVATE.jsonl").read_bytes()))))


if __name__=="__main__":
    main()
