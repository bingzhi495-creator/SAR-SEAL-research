"""Blind scan a single admitted development acquisition with both preregistered detector checkpoints."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from prepare import selected

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY.parent / "sar_rd_cv_training_20261201"))
from train_cv import build_model


def load_chart(path):
    data = np.load(path, allow_pickle=False)
    if data.shape != (512, 512) or not np.isrealobj(data) or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Invalid archived power-only view")
    hi = max(float(np.percentile(data, 99.8)), 1.e-6)
    return torch.from_numpy(np.clip(data.astype(np.float32) / hi, 0, 1)).cuda()[None].repeat(3,1,1)


def run(args):
    args.study = args.study.resolve()
    scene, keys = selected(args.selection)
    paths = sorted((args.work / "images").glob("*.npy"))
    if {p.stem for p in paths} != keys:
        raise ValueError("Unexpected chart cohort")
    if scene in json.loads((args.study / "early_disjoint/admission.json").read_text())["training_products"]:
        raise ValueError("Acquisition was used to train the detector")
    detectors = {"early": args.study / "early_disjoint/private/last.pt",
                 "source": args.study.parent / "sar_rd_cv_training_20261201/runs_local/faster_320_s43_dedup/detector.pt"}
    counts = {}
    torch.set_num_threads(2)
    for tag, path in detectors.items():
        net, _, _ = build_model(SimpleNamespace(model="faster", min_size=448, max_size=640))
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval().cuda()
        result = {}
        with torch.inference_mode():
            for i in range(0,len(paths),4):
                group = paths[i:i+4]
                predictions = net([load_chart(f) for f in group])
                for f, row in zip(group,predictions):
                    result[f.stem] = {field:row[field].cpu().tolist() for field in ("scores","boxes")}
        (args.work/(tag+".json")).write_text(json.dumps(result,separators=(",",":")),encoding="utf8")
        counts[tag] = sum(len(v["scores"]) for v in result.values())
        del net
    shapes = json.loads((args.work/"native_shapes.json").read_text())
    if set(shapes) != keys:
        raise ValueError("Missing independently verified native dimensions")
    out = dict(split="additional retrospective development acquisition", product=scene, charts=len(keys),
               overlapping_early_training_products=0, native_height_min=min(v[0] for v in shapes.values()),
               native_height_max=max(v[0] for v in shapes.values()), native_width=512,
               candidate_counts_before_water_filter=counts, score_floor=.005, max_per_chart=100,
               input="VH only, indexed real float32 local Doppler powers and VH SAFE geometry",
               independent_final_test_score=None)
    args.summary.write_text(json.dumps(out, indent=2)+"\n",encoding="utf8")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","selection","work","summary"):
        p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
