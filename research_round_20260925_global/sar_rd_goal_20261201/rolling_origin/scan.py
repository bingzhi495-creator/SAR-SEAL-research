"""Freeze original image-only proposal scores for the rolling-origin training, calibration and target cohorts."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

STUDY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY/"third_development_signal"))
from infer import load_chart, build_model


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def run(a):
    study=a.study.resolve()
    rolling=study/"rolling_origin/private"
    detectors=read(study/"rolling_origin/training.json")
    held=read(rolling/"geometry.json")
    if set(detectors["products"])!=set(held["accepted"]) or {held["calibration"],held["target"]}&set(detectors["products"]):
        raise ValueError("Unexpected detector training scope")
    if a.cohort=="train":
        ids={r["id"] for r in read(rolling/"train_records.json")}
        images=rolling/"train_vh"
    else:
        date=held[a.cohort].split("_")[5][:8]
        plan=read(study/"third_development_footprint/additional"/date/"private/selection.json")
        if plan["product"]!=held[a.cohort]:
            raise ValueError("Wrong chronological cohort")
        ids=set(plan["chart_ids"])
        images=study/"third_development_signal/additional"/date/"private/images"
    if {p.stem for p in images.glob("*.npy")}!=ids:
        raise ValueError("Incomplete selected projection set")
    torch.set_num_threads(2)
    net,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    net.load_state_dict(torch.load(rolling/"last.pt",map_location="cpu",weights_only=True))
    net.eval().cuda()
    pred={}
    keys=sorted(ids)
    with torch.inference_mode():
        for start in range(0,len(keys),4):
            group=keys[start:start+4]
            for k,rows in zip(group,net([load_chart(images/(k+".npy")) for k in group])):
                pred[k]={f:rows[f].cpu().tolist() for f in ("boxes","scores")}
    (rolling/(a.cohort+"_boxes.json")).write_text(json.dumps(pred,separators=(",",":")),encoding="utf8")
    summary=dict(cohort=a.cohort,images=len(pred),blind_candidates=sum(len(v["scores"]) for v in pred.values()),
                 score_floor=.005,max_per_chart=100,labels_read_by_detector=False,history_used=False)
    a.summary.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--cohort",choices=("train","calibration","target"),required=True)
    p.add_argument("--summary",type=Path,required=True)
    run(p.parse_args())
