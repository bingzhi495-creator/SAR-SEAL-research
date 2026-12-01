"""Verify paired projections against the predeclared chart roster and independent existing VV projections."""
import argparse
import json
from pathlib import Path

import numpy as np

from extra_vv import DATES, read


def run(a):
    existing = a.study / "power_rd_dual/private/images_vv_train"
    train = read(a.study/"early_dual_inputs/private/train_records.json")
    preds = read(a.study/"early_dual_inputs/private/train_boxes.json")
    if {r["id"] for r in train} != set(preds):
        raise ValueError("Early training predictions failed membership check")
    summary = {"early_training_charts":len(train),"early_training_blind_candidates":sum(len(p["scores"]) for p in preds.values()),
               "development_acquisitions": {}}
    for date in DATES:
        geom = a.study/"third_development_footprint"
        signal = a.study/"third_development_signal"
        if date!=DATES[0]:
            geom = geom/"additional"/date
            signal = signal/"additional"/date
        ids = set(map(str,read(geom/"private/selection.json")["chart_ids"]))
        folder = a.study/"early_dual_inputs/private/extra"/date/"vv"
        actual = {p.stem for p in folder.glob("*.npy")}
        if ids!=actual:
            raise ValueError("Missing VV projections")
        identical_nonzero_channels = 0
        both_zero = 0
        zero_inputs = 0
        compared = []
        for key in ids:
            vv = np.load(folder/(key+".npy"), allow_pickle=False)
            vh = np.load(signal/"private/images"/(key+".npy"),allow_pickle=False)
            if vv.shape!=(512,512) or vh.shape!=vv.shape or not np.isfinite(vv).all() or np.any(vv<0):
                raise ValueError("Invalid real projection")
            if np.array_equal(vh,vv):
                if np.any(vv):
                    identical_nonzero_channels += 1
                else:
                    both_zero += 1
                    with np.load(folder.parent/"power"/(key+".npz"),allow_pickle=False) as a_vv:
                        with np.load(signal/"private/packs"/(key+".npz"),allow_pickle=False) as a_vh:
                            zero_inputs += int(not np.any(a_vv["power"]) and not np.any(a_vh["power"]))
            reference = existing/(key+".npy")
            if reference.is_file():
                old = np.load(reference,allow_pickle=False)
                rms = np.sqrt(np.mean((vv.astype(np.float64)-old)**2) / max(np.mean(old.astype(np.float64)**2),1e-30))
                compared.append(float(rms))
        if identical_nonzero_channels or (compared and max(compared)>1.e-5):
            raise ValueError("Unexpected VV-VH duplication or irreproducible archive products")
        summary["development_acquisitions"][date] = dict(charts=len(ids), identical_nonzero_vv_vh=identical_nonzero_channels,
                    both_vv_vh_projections_zero=both_zero, both_original_power_arrays_zero_among_these=zero_inputs,
                    prior_independent_vv_comparisons=len(compared),max_relative_rms=max(compared) if compared else None)
    summary["independent_final_test_score"]=None
    a.out.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
