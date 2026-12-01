"""Apply the exact same linear readout, July threshold rule and geographic restriction to VV+VH."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_large_sar"))
from probe import ARMS, ROUTES, DAYS, TEST, fit_probe, partitions, group_auc, metrics, threshold, put


def run(data):
    cache=data/HERE.name
    with np.load(cache/"inputs.npz") as z:mask=z["mask"]
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as originals:
        train,cal,late,far=[m[mask] for m in partitions(originals)]
        y,swath,day=[originals[k][mask] for k in ("y","swath","day")]
    assert len(mask)==531 and np.array_equal(far,np.load(data/"native_rd_crop_classification/derived/far.npy")[mask])
    scores={};heads={};cuts={};report={}
    for arm in ARMS:
        with np.load(cache/(arm+".npz")) as z:
            views={k:z[k].astype("f8") for k in ("focused","rd")}
        for domain in views:
            pred,heads[arm+"_"+domain]=fit_probe(views,domain,y,train)
            for route,(trained,tested) in ROUTES.items():
                if trained==domain:scores[f"{arm}_{route}"]=pred[tested]
    for route in ROUTES:
        scores["random_mean_"+route]=np.mean([scores[a+"_"+route] for a in ARMS[1:]],axis=0)
    np.savez_compressed(cache/"scores.npz",**scores)
    scopes=dict(train=train,calibration=cal,later=late,later_far=far,**{d:day==d for d in DAYS},
                **{d+"_far":(day==d)&far for d in TEST})
    for arm in (*ARMS,"random_mean"):
        for route in ROUTES:
            k=arm+"_"+route
            s=scores[k]
            source=scores[arm+"_focus_to_focus"] if route=="focus_to_rd" else s
            a,b=threshold(y[cal],source[cal]),threshold(y[cal],s[cal])
            cuts[k]=dict(training_view_july=a,testing_view_july=b)
            groups={}
            for group,m in scopes.items():
                row=dict(training_view_cut=metrics(y[m],s[m],a),testing_view_cut=metrics(y[m],s[m],b))
                if (m&late).any() and not (m&~late).any():row["within_date_swath"]=group_auc(y,s,day,swath,m)
                groups[group]=row
            report[k]=groups
    put(HERE/"heads.json",heads)
    put(HERE/"thresholds.json",cuts)
    put(HERE/"results.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    run(p.parse_args().data)

