"""Scan only the admitted early VH power images with the frozen 94-chart detector."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY / "third_development_signal"))
from infer import load_chart, build_model


def run(a):
    ids = sorted(r["id"] for r in json.loads(a.records.read_text()))
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated admitted chart")
    net,_,_ = build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    net.load_state_dict(torch.load(a.study/"early_disjoint/private/last.pt",map_location="cpu",weights_only=True))
    net.eval().cuda()
    rows = {}
    torch.set_num_threads(2)
    with torch.inference_mode():
        for j in range(0,len(ids),4):
            batch = ids[j:j+4]
            images = [load_chart(a.study/"power_rd_dual/private/images_vh_train"/(k+".npy")) for k in batch]
            for key, hit in zip(batch,net(images)):
                rows[key] = {f:hit[f].cpu().tolist() for f in ("boxes","scores")}
    a.out.write_text(json.dumps(rows,separators=(",",":")),encoding="utf8")
    print("Admitted training charts / blind boxes",len(rows),sum(len(v["scores"]) for v in rows.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("study","records","out"):
        p.add_argument("--"+field,type=Path,required=True)
    run(p.parse_args())
