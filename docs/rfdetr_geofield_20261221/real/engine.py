"""FP32 EMA replay, native rank selection and mask export for the frozen-head study."""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["RFDETR_TELEMETRY_ENABLED"] = "false"
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from pycocotools import mask as codec
from rfdetr.config import RFDETRSegNanoConfig, SegmentationTrainConfig
from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.datasets.io_utils import decode_pil_image_bytes
from rfdetr.models._defaults import MODEL_DEFAULTS
from rfdetr.models.lwdetr import build_model_from_config
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

PINS = {
    5202: ("HRSID_MASK_COMMON_FIT_E24_5202_CENTER_RESTART_PRIVATE_20261110_01/center",
           "011bd30ed056c871be1d61e14d71b3b2b258330a9d20cf2f164ca4a7c4f23c11"),
    5203: ("RFDETR_COMMON5203_E24_ACTUAL_PRIVATE_20261121_02/e24_center",
           "36205b47714057ee24a3916f2bc0d307779ad4aa60e5b39b949bbdf381f31054")
}
LAYOUT = "HRSID_FIT_NATIVE_COCO_LAYOUT_ACTUAL_PRIVATE_20261109_01/train"
DEV = "HRSID_OFFICIAL_PNG_DEV705_AUDIT_ACTUAL_PRIVATE_20261109_01/DEV_IMAGE_ONLY_MANIFEST_PRIVATE.json"
FIT = "HRSID_FIT_NATIVE_QUERY_RETENTION_ACTUAL_PRIVATE_20261109_01/COHORT_PRIVATE.json"
STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"Input digest mismatch for {path.name}")
    return data


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="closed project inputs")
    p.add_argument("--archive", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=PINS, default=5202)
    return p


def load(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(5202)
    path, digest = PINS[args.seed]
    ck = torch.load(io.BytesIO(checked(args.root / path / "NATIVE_ACTUAL_PRIVATE/checkpoint_23.ckpt", digest)),
                    map_location="cpu", weights_only=True)
    config = RFDETRSegNanoConfig(**ck["model_config"])
    assert (config.resolution, config.num_queries, config.group_detr, config.num_select,
            config.num_classes, config.pretrain_weights) == (576, 164, 13, 100, 1, None)
    recipe = args.root / "github_release_20261011/research_round_20260925_global/configs/RFDETR_SEG_NANO_BASELINE_576_E100_20261107.yaml"
    params = yaml.safe_load(recipe.read_bytes())["model"]["train_config"]["init_args"]
    train = SegmentationTrainConfig(**dict(params, dataset_dir=str(args.work)))
    model = build_model_from_config(config, train, defaults=replace(MODEL_DEFAULTS, force_no_pretrain=True))
    cb = ck["callbacks"]["RFDETREMACallback"]
    ema = cb["average_model_state_dict"]
    assert cb["latest_update_step"] == int(ema["n_averaged"]) == 17640 and ck["epoch"] == 23
    weights = {k.removeprefix("module.model."): v for k, v in ema.items() if k.startswith("module.model.")}
    model.load_state_dict(weights, strict=True)
    assert all(torch.equal(v, weights[k]) and torch.isfinite(v).all() for k, v in model.state_dict().items())
    model.requires_grad_(False).eval().cuda()
    tr = make_coco_transforms_square_div_64("val", 576, multi_scale=False, expanded_scales=False,
            skip_random_resize=True, patch_size=config.patch_size, num_windows=config.num_windows,
            aug_config=None, scale_jitter=train.scale_jitter, gpu_postprocess=False)

    def prepare(image):
        x, _ = tr(image, None)
        assert x.shape == (3, 576, 576)
        return nested_tensor_from_tensor_list([x], block_size=config.patch_size * config.num_windows).to("cuda")
    return model, prepare


def manifest(root, split):
    if split == "dev":
        rows = json.loads(checked(root/DEV, "39a40d089d4a54448fe6efca8ea5cc98ad1eb7c0587815f3dd9a3b097173e78f"))
        assert len(rows) == 705
    else:
        cohort = json.loads(checked(root/FIT, "70e9a0e8fb30f5ba70b48b9067c1b95d07bfec23d6b248d92c5983727acceb6e"))
        rows = sorted((r for r in cohort["images"] if r["core"]), key=lambda r: r["decoded_rgb_sha256"])
        assert len(rows) == 109 and cohort["fit_only"]
    return rows


def images(args, split):
    if split == "rsdd":
        from rsdd import samples
        yield from samples(args.root)
        return
    rows = manifest(args.root, split)
    archive = ZipFile(args.archive) if split == "dev" else None
    try:
        for row in rows:
            data = archive.read(row["member"]) if archive else (args.root/LAYOUT/row["native_basename"]).read_bytes()
            assert sha(data) == row["encoded_sha256"]
            image, _ = decode_pil_image_bytes(data, draft_size=None)
            assert sha(np.asarray(image).tobytes()) == row["decoded_rgb_sha256"]
            yield row, image
    finally:
        if archive:
            archive.close()


def native(raw):
    p = raw["pred_logits"][0].sigmoid()
    joint = p.flatten().argsort(descending=True, stable=True)[:100]
    ix = torch.where(joint % 2 == 0)[0]
    return (joint[ix] // 2).tolist(), (ix+1).tolist(), p[:, 0].tolist()


def encode(data):
    return (json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)+"\n").encode()


def raster(logits, hw):
    # Detect column-major RLE transitions on device to avoid dense host copies.
    h, w = hw
    planes = F.interpolate(logits[:, None], size=hw, mode="bilinear", align_corners=False)[:, 0] > 0
    flat = planes.transpose(1, 2).flatten(1)
    transitions = torch.cat((flat[:, :1], flat[:, 1:] != flat[:, :-1]), 1)
    idx = torch.where(transitions.flatten())[0].cpu().numpy()
    parts = np.split(idx % (h*w), np.searchsorted(idx, np.arange(1, len(planes)) * (h*w)))
    uncompressed = [dict(size=[h, w], counts=np.diff(np.r_[0, v, h*w]).tolist()) for v in parts]
    rles = codec.frPyObjects(uncompressed, h, w)
    return [dict(size=r["size"], counts=r["counts"].decode("ascii")) for r in rles]


def emit(out, raw, row, hw, ordinal, masks, capture=False):
    ids, ranks, scores = native(raw)
    assert torch.isfinite(masks).all()
    selected = masks[0, ids]
    rles = raster(selected, hw)
    iid = row["image_id"]
    stock = dict(image_id=iid, raw_query_count=164, native_count=100, unmapped_slot1_count=100-len(ids),
                 native_ranks=ranks, coco=[dict(image_id=iid, category_id=1, score=scores[i], segmentation=r)
                                          for i, r in zip(ids, rles, strict=True)])
    with (out/STOCK).open("ab") as stream:
        stream.write(encode(stock))
    if capture:
        all_rles = [None]*164
        for q, rle in zip(ids, rles):
            all_rles[q] = rle
        area = codec.area(rles)
        keep = np.flatnonzero((area >= 32) & (area < 1024)).tolist()
        name = f"RAW_LOGITS/{ordinal:03d}.npy"
        values = selected[keep].cpu().numpy()
        np.save(out/name, values, allow_pickle=False)
        data = (out/name).read_bytes()
        desc = dict(relative_path=name, sha256=sha(data), bytes=len(data), shape=list(values.shape),
                    candidates=[dict(logit_row=j, query_id=ids[i], native_rank=ranks[i], score=scores[ids[i]],
                                     predicted_area=int(area[i])) for j, i in enumerate(keep)])
        filename = row.get("native_basename") or Path(row["file_name"]).stem+".png"
        probs = raw["pred_logits"][0].sigmoid().flatten()
        joint = probs.argsort(descending=True, stable=True)[:100]
        block = dict(image_id=iid, source_prefix=row.get("group") or filename.split("_", 1)[0],
                     joint_query_ids=(joint//2).tolist(), joint_labels=(joint%2).tolist(),
                     joint_scores=probs[joint].tolist(),
                     native_basename=filename, image_content_sha256=row["decoded_rgb_sha256"],
                     encoded_sha256=row["encoded_sha256"], native_ids=ids, native_ranks=ranks,
                     ship_scores=scores, all_rles=all_rles, raw_boxes_cxcywh=raw["pred_boxes"][0].tolist(),
                     raw_classifier_logits=raw["pred_logits"][0].tolist(), logit_capture=desc)
        with (out/"QUERIES_PRIVATE.jsonl").open("ab") as stream:
            stream.write(encode(block))
    return stock


@torch.no_grad()
def replay(args):
    model, prepare = load(args)
    out = args.work/str(args.seed)/"dev/base"
    out.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    count = 0
    for n, (row, image) in enumerate(images(args, "dev"), 1):
        raw = model(prepare(image))
        stock = emit(out, raw, row, image.size[::-1], n, raw["pred_masks"])
        count += len(stock["coco"])
        if n % 100 == 0 or n == 1:
            print("replay", n, count, time.perf_counter()-t, flush=True)
    digest = sha((out/STOCK).read_bytes())
    result = dict(seed=args.seed, images=n, mapped=count, stock_sha256=digest,
                  seconds=time.perf_counter()-t, checkpoint=PINS[args.seed][1])
    print(result, flush=True)
    assert n == 705 and count == {5202:67386, 5203:64859}[args.seed]
    if args.seed == 5202:
        assert digest == "da55f2d3f9bbf08b26d5fae76606b2496a5b482c5fb61f4fab53c23172e5c06e"
    else:
        assert digest == "adfdc9c36174e648dcf6aa07cc132de5a2976c786c3ae46403e298cc9dc0bcb2"
    (out/"replay.json").write_bytes(encode(result))


if __name__ == "__main__":
    replay(parser().parse_args())
