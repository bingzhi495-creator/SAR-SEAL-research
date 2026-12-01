"""Fit blind-proposal power heads, calibrate on July 6, then transfer fixed cutoffs to July 19."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import joblib
import numpy as np
from shapely.ops import unary_union

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"early_dual_transfer"))
from experiment import apply, features, fit, load, save, score, select, spatial, summarize, training_targets
from admit import footprint

FAMILIES=("early","expanded")
DAYS={"calibrate":"20200706","holdout":"20200719"}


def train(a):
    records=load(a.records)
    proposals=load(a.boxes)
    keys=sorted(proposals,key=int)
    owner={r["id"]:r["scene"] for r in records}
    assert len(owner)==len(records) and set(keys)==set(owner)
    training_scenes=sorted(set(owner.values()))
    geometry=ROOT/"third_development_footprint/additional"
    selections=[load(geometry/d/"private/selection.json") for d in DAYS.values()]
    cutoff=selections[0]["product"].split("_")[5]
    assert all(s.split("_")[6]<cutoff for s in training_scenes)
    labels=ROOT/"intake_local/full_labels/train"
    def chip(k):
        return footprint(ET.parse(labels/f"DB_OPENSAR_VD_{k}.xml").getroot())
    evaluation=unary_union([chip(k) for s in selections for k in s["chart_ids"]])
    assert not any(evaluation.intersects(chip(k)) for k in keys)
    data,raw,owners,ordered=features(proposals,a.vv,a.vh)
    assert ordered==keys
    roles=training_targets(records,proposals)
    target=np.concatenate([roles[k] for k in keys])
    heads={}
    diagnostics={}
    saved_early=None
    if a.family=="early":
        assert len(keys)==37 and len(training_scenes)==2
        saved_early=joblib.load(ROOT/"early_dual_transfer/private/heads.joblib")
    else:
        registered=load(ROOT/"rolling_origin/supervision.json")
        assert len(keys)==registered["rerank_charts"]
        assert set(training_scenes)==set(registered["by_product"])
    for mode,(x,ok) in data.items():
        heads[mode]=fit(x,target,ok)
        second=fit(x,target,ok)
        fitted=score(x,*heads[mode],raw,ok)
        repeat=score(x,*second,raw,ok)
        err=float(np.max(np.abs(fitted-repeat)))
        assert err<1e-10
        detail=dict(repeat_fit_max_abs_training_score_difference=err,effective_examples=dict(Counter(target[ok&(target!="ignore")])))
        if saved_early:
            verify=float(np.max(np.abs(fitted-score(x,*saved_early[mode],raw,ok))))
            assert verify<1e-9
            detail["original_early_fit_max_abs_training_score_difference"]=verify
        diagnostics[mode]=detail
    by_scene={}
    for s in training_scenes:
        rows=[r for r in records if r["scene"]==s]
        unique={}
        for r in rows:
            for obj in r["objects"]:
                role=obj["role"]
                assert unique.setdefault(obj["event"],role)==role
        by_scene[s]=dict(n_charts=len(rows),source_chart_pools=dict(Counter(r["group"] for r in rows)),
              source_object_rows=dict(Counter(o["role"] for r in rows for o in r["objects"])),
              unique_source_object_roles=dict(Counter(unique.values())),
              candidate_roles=dict(Counter(t for r in rows for t in roles[r["id"]])))
        if a.family=="expanded":
            counts=registered["by_product"][s]
            assert by_scene[s]["unique_source_object_roles"]=={k:counts["rerank_"+k+"_objects"]
                 for k in ("ship","nonship","unknown") if counts.get("rerank_"+k+"_objects",0)}
    output=OUT/a.family
    (output/"private").mkdir(parents=True,exist_ok=True)
    joblib.dump(heads,output/"private/heads.joblib")
    save(output/"training.json",dict(charts=len(keys),candidate_count=len(target),by_acquisition=by_scene,
         date_cutoff_exclusive=cutoff,overlap_training_chips_with_july_evaluation=0,
         roles=dict(Counter(target)),verification=diagnostics))
    print(a.family,len(keys),len(target),len(training_scenes),flush=True)


def evaluate(a):
    output=OUT/a.family
    date=DAYS[a.stage]
    cut_file=output/"july06_locked_thresholds.json"
    if a.stage=="holdout":
        cuts=load(cut_file)
        assert cuts["date"]=="20200706" and cuts["coast"]=="ne"
        thresholds=cuts["models"]
    else:
        thresholds=None
    heads=joblib.load(output/"private/heads.joblib")
    evidence=ROOT/"third_development_footprint/additional"/date/"private"
    input_path=ROOT/"third_development_signal/additional"/date/"private"
    selection=load(evidence/"selection.json")
    if a.family=="early":
        proposal=input_path/"early.json"
    else:
        if a.boxes is None:
            raise ValueError("Expanded detector proposals are required")
        proposal=a.boxes
    assert set(load(proposal))==set(selection["chart_ids"])
    paths,roster=apply(heads,proposal,ROOT/"early_dual_inputs/private/extra"/date/"vv",
                       input_path/"images",output/"private"/date)
    result={}
    for coast in ("ne","gshhg"):
        area,roles,calls=spatial(paths,evidence/f"water_{coast}.geojson",evidence/"searchable.geojson",
                                 evidence/"source.csv",input_path/"native")
        if thresholds is None:
            thresholds=select(area,roles,calls)
            save(cut_file,dict(date=date,coast=coast,models=thresholds))
        rec=summarize(area,roles,calls,thresholds)
        if a.stage=="calibrate":
            scene=selection["product"]
            rec["full_scorelist_max_associated"]={m:dict(Counter(k for _,k in z[scene])) for m,z in calls.items()}
        result[coast]=rec
    save(output/(date+".json"),dict(family=a.family,date=date,product=selection["product"],roster=roster,coasts=result))
    print(a.family,date,thresholds,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("train",*DAYS))
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("--records",type=Path)
    cli.add_argument("--boxes",type=Path)
    cli.add_argument("--vv",type=Path,default=ROOT/"power_rd_dual/private/images_vv_train")
    cli.add_argument("--vh",type=Path,default=ROOT/"power_rd_dual/private/images_vh_train")
    args=cli.parse_args()
    if args.stage=="train":
        if args.family=="early":
            args.records=ROOT/"early_dual_inputs/private/train_records.json"
            args.boxes=ROOT/"early_dual_inputs/private/train_boxes.json"
        if args.records is None or args.boxes is None:
            cli.error("Expanded training requires --records and --boxes")
        train(args)
    else:
        evaluate(args)
