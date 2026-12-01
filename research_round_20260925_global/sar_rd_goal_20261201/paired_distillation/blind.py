"""Evaluate identical blind boxes with a prespecified raw-plus-student logit mean."""
from collections import Counter
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import expit,logit
from shapely.geometry import shape
from shapely.prepared import prep

from prepare import ROOT,OUT,PRIVATE,read,save
sys.path.insert(0,str(ROOT/"early_dual_transfer"))
from experiment import replace_scores,spatial,select,summarize,curve,geocode


def main(readout):
    s=ROOT/"third_development_footprint/additional/20200706/private"
    native=ROOT/"third_development_signal/additional/20200706/private/native"
    raw_path=ROOT/"rolling_proposals/expanded/20200706/private/zero100.json"
    original=read(raw_path)
    keys=sorted(original,key=int)
    prior=np.concatenate([original[k]["scores"] for k in keys])
    idx=np.load(PRIVATE/"blind_indices.npy",allow_pickle=False)
    assert len(set(idx))==len(idx)
    paths={"raw":raw_path}
    valid=np.zeros(len(prior),dtype=int)
    valid[idx]=1
    valid_path=PRIVATE/"blind_window_valid.json"
    save(valid_path,replace_scores(keys,original,valid))
    name="readout_student_scores.npz" if readout else "student_scores.npz"
    pred_dir=PRIVATE/"readout" if readout else PRIVATE
    # A constant 0.5 student exposes changes from the fallback mask and score scale alone.
    neutral=prior.copy()
    neutral[idx]=expit(.5*logit(np.clip(prior[idx],1e-6,1-1e-6)))
    paths["constant_mask_control"]=pred_dir/"blind_constant.json"
    save(paths["constant_mask_control"],replace_scores(keys,original,neutral))
    with np.load(PRIVATE/name,allow_pickle=False) as scorefile:
        for mode in ("labels","paired","shuffled"):
            pred=scorefile[mode+"_blind"].mean(axis=0)
            p=prior.copy()
            p[idx]=expit(.5*(logit(np.clip(prior[idx],1e-6,1-1e-6))+logit(np.clip(pred,1e-6,1-1e-6))))
            paths[mode]=pred_dir/("blind_"+mode+".json")
            save(paths[mode],replace_scores(keys,original,p))
    area,roles,marks=spatial(paths,s/"water_ne.geojson",s/"searchable.geojson",s/"source.csv",native)
    scene=next(iter(area))
    truths=roles[scene]
    thresholds=select(area,roles,marks)
    results=summarize(area,roles,marks,thresholds)
    ap={}
    for mode,values in marks.items():
        prev=0.
        value=0.
        for z in curve(values[scene],truths["ship"],area[scene]):
            if z["precision"] is not None:
                value+=(z["recall"]-prev)*z["precision"]
            prev=z["recall"]
        ap[mode]=dict(geographic_average_precision=value,maximum_recall_emitted=prev)
    regions={scene:prep(shape(read(s/"water_ne.geojson")["features"][0]["geometry"]))}
    pieces={f["properties"]["id"]:prep(shape(f["geometry"])) for f in read(s/"searchable.geojson")["features"]}
    args=SimpleNamespace(validation=native,safe=ROOT/"engineering_local/safe_annotations",predictions=valid_path,format="projected")
    evaluated=geocode(args,regions,pieces,expected_charts=len(keys))[scene]
    result=dict(july06_only=True,unchanged_boxes=len(prior),sea_proposals_before_dedup=len(evaluated),
                sea_use_student=sum(int(v[0]) for v in evaluated),conditional_on_known_centres=False,
                ap=ap,operating_points=results)
    save((OUT/"readout" if readout else OUT)/"blind_results.json",result)
    print(ap,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--readout",action="store_true")
    main(cli.parse_args().readout)
