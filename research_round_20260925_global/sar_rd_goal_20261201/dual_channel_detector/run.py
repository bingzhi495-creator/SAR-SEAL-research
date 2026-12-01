"""Keep the detector and supervision fixed across empirical polarimetric channel choices."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
LOCAL = OUT / "private"
MODES = ("vh", "vv", "dual", "rotated")
DATES = {"calibrate":"20200706", "apply":"20200719"}
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=None if compact else 2, allow_nan=False)+"\n", encoding="utf8")


def dirs(date=None):
    if date:
        return (ROOT/"third_development_signal/additional"/date/"private/images",
                ROOT/"early_dual_inputs/private/extra"/date/"vv")
    return (ROOT/"rolling_origin/private/train_vh", ROOT/"rolling_origin/private/train_vv")


def normalize(path):
    a = np.load(path, allow_pickle=False)
    if a.shape != (512,512) or a.dtype != np.float32 or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Expected a measured nonnegative float32 amplitude image")
    return np.clip(a/max(float(np.percentile(a,99.8)),1.e-6),0,1)


def channels(key, directories, mode):
    if mode in ("vh","vv"):
        a = normalize(directories[int(mode=="vv")] / (key+".npy"))
        return np.stack((a,a,a))
    vh, vv = [normalize(d/(key+".npy")) for d in directories]
    if mode == "rotated":
        vv = vv[::-1,::-1]
    return np.stack((vh,vv,(vh+vv)*.5))


def weight(mode):
    if mode=="vh":
        return ROOT/"paired_detector/private/paired328/last.pt"
    return LOCAL/mode/"last.pt"


def train(mode):
    import torch
    from focused_adapt import train_focused
    train_dirs = dirs()
    ids = {p.stem for p in train_dirs[0].glob("*.npy")}
    assert ids == {p.stem for p in train_dirs[1].glob("*.npy")} and len(ids)==328
    records = sorted((r for r in read(ROOT/"rolling_origin/private/base_records.json") if r["id"] in ids),
                     key=lambda r:Path(r["path"]).name)
    sources = {r["scene"] for r in records}
    groups = {g: [(Path(r["id"]+".npy"),r["positive"],r["ignore"]) for r in records if r["group"]==g]
              for g in ("ship","nonship")}
    assert len(sources)==5 and [len(v) for v in groups.values()]==[228,100]
    def load_channels(sample, rng):
        path, true, ignored = sample
        a = torch.from_numpy(channels(path.stem, train_dirs, mode))
        boxes = torch.as_tensor(true+ignored,dtype=torch.float32).reshape(-1,4)
        labels = torch.tensor([1]*len(true)+[-1]*len(ignored),dtype=torch.long)
        if rng.random()<.5:
            a = a.flip(-1)
            boxes[:,[0,2]]=512-boxes[:,[2,0]]
        return a.cuda(), dict(boxes=boxes.cuda(),labels=labels.cuda())
    initial = ROOT.parent/"sar_rd_cv_training_20261201/runs_local/faster_320_s43_dedup/detector.pt"
    summary = dict(mode=mode, distinct_train_acquisitions=len(sources), positive_charts=228, explicit_negative_charts=100,
                   initialization="SSDD-only source, before any local OpenSAR supervision",
                   grouping="same stable original TIFF-basename order as paired328")
    with patch.object(train_focused, "load_chart", load_channels):
        train_focused.run(SimpleNamespace(teacher=initial, weights=weight(mode), summary=OUT/(mode+"_fit.json")),
                          (groups["ship"],groups["nonship"],summary))


def scan(mode, split):
    import torch
    from focused_reference import build_model
    torch.set_num_threads(2)
    date = DATES[split]
    directories = dirs(date)
    ids = sorted(read(ROOT/"third_development_footprint/additional"/date/"private/selection.json")["chart_ids"])
    assert set(ids)=={p.stem for p in directories[0].glob("*.npy")}=={p.stem for p in directories[1].glob("*.npy")}
    assert len(ids)==(68 if split=="calibrate" else 364)
    net,_,_ = build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    net.load_state_dict(torch.load(weight(mode),weights_only=True,map_location="cpu"))
    net.eval().cuda()
    predictions = {}
    with torch.inference_mode():
        for i in range(0,len(ids),4):
            batch=ids[i:i+4]
            inputs=[torch.from_numpy(channels(key,directories,mode)).cuda() for key in batch]
            for k,result in zip(batch,net(inputs)):
                predictions[k]={f:result[f].cpu().tolist() for f in ("boxes","scores")}
    if mode=="vh":
        prior=read(ROOT/"paired_detector/private/paired328"/(date+".json"))
        if prior!=predictions:
            raise ValueError("VH candidate replay differs from original")
    write(LOCAL/mode/(date+".json"),predictions,compact=True)
    return dict(charts=len(ids), chart_candidates=sum(len(v["scores"]) for v in predictions.values()),
                vh_exact_candidate_replay=True if mode=="vh" else None)


def measure(split):
    from equal_budget_flights.score import geometry, mark, fixed, curve
    from paired_detector.frontier import summarize
    date = DATES[split]
    locked = {} if split=="calibrate" else read(OUT/"thresholds.json")
    result = {}
    for coast in ("ne","gshhg"):
        result[coast] = {}
        geom = geometry(date,coast)
        for mode in MODES:
            marks, n, area = mark(date,LOCAL/mode/(date+".json"),geom)
            points = curve(marks,n,area)
            if coast=="ne" and split=="calibrate":
                feasible = [p for p in points if p["precision"] is not None and p["precision"]>=.9 and p["fp_per_1000_km2"]<=1]
                picks = {k:next((p for p in points if p["recall"]>=r),None) for k,r in (("coverage",.8),("half",.5))}
                picks["strict"]=max(feasible,key=lambda p:(p["recall"],p["threshold"]),default=None)
                locked[mode]={k:p["threshold"] if p else None for k,p in picks.items()}
            row=dict(reference_ships=n,area_km2=area,all_candidate_tp=sum(k=="tp" for _,k in marks),
                     ap=summarize(marks,n,area)["interpolated_ap"],
                     workpoints={k:fixed(marks,n,area,t) for k,t in locked[mode].items()})
            if mode=="vh":
                ref=read(ROOT/"paired_detector"/("calibration.json" if split=="calibrate" else "holdout.json"))["paired328"][coast]
                assert {k:row[k] for k in ("reference_ships","area_km2","all_candidate_tp")} == {k:ref[k] for k in ("reference_ships","area_km2","all_candidate_tp")}
                assert all(row["workpoints"][k]==ref["workpoints"][k] for k in ("coverage","strict"))
            result[coast][mode] = row
    if split=="calibrate":
        write(OUT/"thresholds.json",locked)
    write(OUT/(date+"_results.json"),result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","scan","score"))
    cli.add_argument("argument")
    args=cli.parse_args()
    if args.stage=="fit" and args.argument in MODES[1:]:
        train(args.argument)
    elif args.stage=="scan" and args.argument in DATES:
        write(OUT/(DATES[args.argument]+"_scan.json"),{m:scan(m,args.argument) for m in MODES})
    elif args.stage=="score" and args.argument in DATES:
        measure(args.argument)
    else:
        cli.error("Unknown mode or split")
