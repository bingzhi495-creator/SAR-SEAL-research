"""Replay one complete pre-existing validation batch to verify both frozen detector entry points."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from infer import build_model, load_chart


def run(a):
    study = a.study.resolve()
    paths = sorted((study / "power_rd_projection/private/ridge").glob("*.npy"))[:4]
    if len(paths) != 4:
        raise ValueError("Need a full original batch")
    checkpoints = {"early": study / "early_disjoint/private/last.pt",
                   "ssdd": study.parent / "sar_rd_cv_training_20261201/runs_local/faster_320_s43_dedup/detector.pt"}
    results = {}
    torch.set_num_threads(2)
    for tag, src in checkpoints.items():
        refs = json.loads((study / "early_disjoint/private" / (tag+".json")).read_text())
        net,_,_ = build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
        net.load_state_dict(torch.load(src,map_location="cpu",weights_only=True))
        net.eval().cuda()
        with torch.inference_mode():
            batch = net([load_chart(p) for p in paths])
        count = 0
        errors = {"boxes":0., "scores":0.}
        for path, actual in zip(paths,batch):
            target = refs[path.stem]
            count += len(target["scores"])
            for field in errors:
                x = actual[field].cpu().numpy()
                y = np.asarray(target[field], dtype=np.float32).reshape(x.shape)
                errors[field] = max(errors[field], float(np.max(np.abs(x-y),initial=0)))
        results[tag] = dict(charts=4, candidates=count, max_absolute_error=errors)
        del net
    if any(max(rec["max_absolute_error"].values()) > 1.e-4 for rec in results.values()):
        raise ValueError("Frozen reference batch did not reproduce")
    a.out.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
