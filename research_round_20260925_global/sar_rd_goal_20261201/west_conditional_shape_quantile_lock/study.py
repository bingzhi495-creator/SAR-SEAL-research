"""Test date-conditional unlabeled score scales for a locked reference ranking."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

HERE=Path(__file__).resolve().parent
FOLDER=HERE.parent/"west_conditional_shape_tail_rank"
S=runpy.run_path(str(FOLDER/"study.py"))
EARLY,LATE=S["EARLY"],S["LATE"]
METHODS=(S["BASE"],*S["ARMS"])
COUNTS=(3001,8011,7591,23015)


def without_truth(data, names):
    bank={}
    digest={}
    for day in names:
        f=data/f"{day}_features.npz"
        with np.load(f,allow_pickle=False) as value:
            x=value["full_features"].astype(np.float64)
        n=COUNTS[(EARLY+LATE).index(day)]
        if x.shape!=(n,26) or not np.isfinite(x).all():
            raise ValueError("Published full candidate population changed")
        bank[day]=x
        digest[day]=sha256(x.astype("<f8").tobytes()).hexdigest()
    return bank,digest


def midrank(query, measure):
    samples=np.sort(measure)
    left=np.searchsorted(samples,query,side="left")
    right=np.searchsorted(samples,query,side="right")
    return (left+right)/(2*len(samples))


def project(train,test,pools):
    x,y,days=train
    test_x,test_y,test_days=test
    combined=np.vstack([test_x,*[pools[d] for d in pools]])
    all_scores,ledger,pairs=S["score_cases"]((x,y,days),combined,test_days)
    raw={}
    relative={}
    reference_positions=np.r_[0,np.cumsum([len(pools[day]) for day in pools])]+len(test_x)
    for method,value in all_scores.items():
        raw[method]=value[:len(test_x)]
        relative[method]=np.zeros(len(test_x))
        for i,d in enumerate(pools):
            selected=test_days==d
            background=value[reference_positions[i]:reference_positions[i+1]]
            relative[method][selected]=midrank(raw[method][selected],background)
    return raw,relative,ledger,pairs


def check_fit(saved,current):
    for method, rows in current.items():
        if any(observed["fit"]!=expected["fit"]
               for observed,expected in zip(rows,saved[method],strict=True)):
            raise ValueError("Model state changed when adding unlabeled calibration scores")


def run(data,destination):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    early, early_hash=S["load"](data,EARLY,(172,145))
    x,y,day=early
    prior_lock=json.loads((FOLDER/"calibration.json").read_bytes())
    prior_result=json.loads((FOLDER/"results.json").read_bytes())
    early_pool,early_pool_hash=without_truth(data,EARLY)
    a={key:np.zeros(len(y)) for key in METHODS}
    b={key:np.zeros(len(y)) for key in METHODS}
    for key in EARLY:
        test=day==key
        raw,normal,ledger,pairs=project((x[~test],y[~test],day[~test]),(x[test],y[test],day[test]),{key:early_pool[key]})
        check_fit(prior_lock["folds"][key]["fit"],ledger)
        for method in METHODS:
            a[method][test]=raw[method]
            b[method][test]=normal[method]
    for method in METHODS:
        plain=S["choose"](a[method],y,day)
        wanted=prior_lock["working_points"][method]
        if not np.isclose(plain["cut"],wanted["cut"],rtol=0,atol=1e-12) or plain["accepted_ship_count"]!=wanted["accepted_ship_count"]:
            raise ValueError("Previous raw cutoff did not reproduce before late read")
    cuts={name:S["choose"](s,y,day) for name,s in b.items()}
    commit=S["save"](destination/"calibration.json",{"fixed_working_points":cuts,"early_label_sources":early_hash,
        "early_unlabeled_input_sha256":early_pool_hash,"original_models_and_raw_cut_reproduced":True,
        "late_inputs_read_before_lock":False,"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()})
    print("Unlabeled-scale calibration locked",commit,flush=True)
    late,late_hash=S["load"](data,LATE,(143,248))
    late_pool,late_pool_hash=without_truth(data,LATE)
    late=tuple(late)
    raw,scaled,trained,_=project((x,y,day),late,late_pool)
    check_fit(prior_result["final_fit"],trained)
    zx,zy,zd=late
    outcomes={}
    for label,where in (("pooled",np.ones(len(zy),dtype=bool)),*((s,zd==s) for s in LATE)):
        out={}
        for arm in METHODS:
            prev=S["measurements"](raw[arm][where],zy[where],prior_lock["working_points"][arm]["cut"])
            reference=prior_result["outcomes"][label][arm]
            if prev["frozen_point"]!=reference["frozen_point"] or not np.isclose(prev["roc_auc"],reference["roc_auc"],rtol=0,atol=1e-10):
                raise ValueError("Late fixed reference scores changed")
            new=S["measurements"](scaled[arm][where],zy[where],cuts[arm]["cut"])
            out[arm]={"raw":prev,"unlabeled_quantile":new,"roc_auc_change":new["roc_auc"]-prev["roc_auc"]}
        outcomes[label]=out
    return S["save"](destination/"results.json",{"frozen_calibration_sha256":commit,"late_label_sources":late_hash,
                       "late_unlabeled_input_sha256":late_pool_hash,"equivalent_final_fit_confirmed":True,
                       "results":outcomes,"formal_independent_water_km2":0,"candidate_scores_or_locations_written":0})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--output-dir",type=Path,default=HERE)
    args=parser.parse_args()
    print(run(args.data,args.output_dir))
