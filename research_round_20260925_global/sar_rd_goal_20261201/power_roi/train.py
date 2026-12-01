"""Fit the existing ROI classifier on power images and measure its update on fixed proposals."""
import argparse
import copy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_adapt"))
from adapt_roi import adapt, build_model, features, image


@torch.inference_mode()
def corrected(net, before, img, data):
    if len(data["scores"]) != len(data["boxes"]):
        raise ValueError("Unequal input boxes and scores")
    if not len(data["boxes"]):
        return []
    tensors, _ = net.transform([img], None)
    fmap = net.backbone(tensors.tensors)
    h, w = tensors.image_sizes[0]
    boxes = img.new_tensor(data["boxes"]) * img.new_tensor([w,h,w,h]) / 512
    pooled = net.roi_heads.box_roi_pool(fmap, [boxes], tensors.image_sizes)
    vec = net.roi_heads.box_head(pooled)
    delta = net.roi_heads.box_predictor.cls_score(vec) - before(vec)
    original = torch.tensor(data["scores"], dtype=torch.float64, device=img.device)
    if not torch.all((original > 0) & (original < 1)):
        raise ValueError("Input probabilities must be finite and strictly interior")
    return torch.sigmoid(torch.logit(original) + (delta[:,1]-delta[:,0]).double()).cpu().tolist()


def run(a):
    torch.manual_seed(23)
    torch.set_num_threads(4)
    net, _, _ = build_model(SimpleNamespace(model="faster", min_size=448, max_size=640))
    net.load_state_dict(torch.load(a.teacher, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).cuda()
    original = copy.deepcopy(net.roi_heads.box_predictor.cls_score)
    rec = json.loads(a.records.read_text(encoding="utf8"))
    if len(rec) != 240 or len({r["scene"] for r in rec}) != 10 or len({r["id"] for r in rec}) != 240:
        raise ValueError("Training cohort mismatch")
    rng = random.Random(23)
    bank = [features(net, image(a.train/f"{r['id']}.npy","cuda"), r["objects"], rng) for r in rec]
    result = adapt(net, bank, rec, 320)
    del bank
    proposal = json.loads(a.proposals.read_text(encoding="utf8"))
    if len(proposal) != 311 or set(proposal) & {r["id"] for r in rec}:
        raise ValueError("Validation charts incomplete or overlap with training")
    rows = {}
    for key, item in proposal.items():
        p = corrected(net, original, image(a.validation/f"{key}.npy","cuda"), item)
        if len(p) != len(item["boxes"]) or not np.isfinite(p).all():
            raise ValueError("Invalid output")
        rows[key] = {"boxes":item["boxes"],"scores":p}
    a.predictions.write_text(json.dumps(rows,separators=(",",":")),encoding="utf8")
    summary = dict(updates=320, batch_charts=2, seed=23, variable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                   training=result, charts=len(rows), unchanged_boxes=sum(len(d["boxes"]) for d in rows.values()),
                   test="unscored")
    a.summary.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher","records","train","proposals","validation","predictions","summary"):
        p.add_argument("--"+key, type=Path, required=True)
    run(p.parse_args())
