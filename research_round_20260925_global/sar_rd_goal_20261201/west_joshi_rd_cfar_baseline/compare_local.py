"""Compare pre-existing all_local with classical RD on identical observation support."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

import cfar

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/"west_rd_aperture_scale_coupling"/"local_support"
METHODS=("original","all_local",*cfar.ARMS)


def prepare(data,project,day,scopes,r,learner,weights,width):
    reference,receipt=cfar.prepare(r,data,day,scopes)
    for key in scopes:
        original,high,raw=reference[key]
        old=learner["open_bank"](data,project,day,key)
        np.testing.assert_array_equal(old.calls,original)
        active=old.calls[:,0]>=r.CUT
        np.testing.assert_array_equal(old.calls[active],high)
        voters=old.valid&active
        result=learner["correction"](old.calls,voters,learner["local_design"](old.variables),weights,width)
        x=np.column_stack((high[:,0],result[active,0],raw))
        support=np.isfinite(raw).all(1)&voters[active]
        x[~support]=np.nan
        reference[key]=(original,high,x)
    return reference,receipt


def rank(r,frames,arm):
    rows={}
    for day,(g,high,x) in frames.items():
        valid=np.isfinite(x).all(1)
        modified=high[valid].copy()
        modified[:,0]=x[valid,METHODS.index(arm)]
        rows[day]=g.mark(modified)
    return r.engine.rank_inputs(rows)


def run(data,project,output):
    r=SimpleNamespace(**runpy.run_path(str(HERE.parent/"rd_native_spectral_filter/rd_filter.py")))
    learner=runpy.run_path(str(PRIOR/"study_local.py"))
    engine=r.engine
    saved=engine.audit.read(PRIOR/"lock.json")
    heads,receipt=learner["train"](data,project)
    assert receipt==saved["fit"]
    width=saved["selected"]["all_local"]["cal_recall80"]["strength"]
    early={d:prepare(data,project,d,("full",),r,learner,heads["local"],width) for d in r.wind["EARLY"]}
    frames={d:cfar.attach(r,data,project,d,"full",o[0]["full"],True) for d,o in early.items()}
    score=engine.earlier_score
    n,a=engine.EXPECTED_TRAIN_AND_LOCK
    anchor=score.snapshot(rank(r,frames,"original"),r.CUT,n,a)
    visible=anchor["tp"]
    assert visible>0
    thresholds={}
    for arm in METHODS:
        observed=rank(r,frames,arm)
        cutoff=score.summarize(observed,visible,a)["cal_recall80"]
        thresholds[arm]=score.snapshot(observed,cutoff,visible,a)
    file=output/"matched_local_lock.json"
    engine.save(file,{"learned_width_from_public_july_lock":width,"learned_fitted_value_sha256":receipt["unchanged_parent_local_sha256"],
        "shared_support":{d:int(np.isfinite(v[2]).all(1).sum()) for d,v in frames.items()},
        "shared_matched_july_ships":visible,"shared_july_thresholds":thresholds,
        "comparison_follows_prior_development_measurements":True,"late_reference_read_before_new_threshold_lock":False})
    lock_sha=sha256(file.read_bytes()).hexdigest()
    print("matched July lock",lock_sha,"ship support",visible,flush=True)
    late={d:prepare(data,project,d,tuple(engine.SCOPES),r,learner,heads["local"],width) for d in r.wind["LATE"]}
    scored={}
    for scope,(a,n) in engine.SCOPES.items():
        frames={d:cfar.attach(r,data,project,d,scope,o[0][scope],False) for d,o in late.items()}
        old=rank(r,frames,"original")
        target=score.snapshot(old,thresholds["original"]["threshold"],n,a)["tp"]
        table={}
        for arm,early_point in thresholds.items():
            raw=rank(r,frames,arm)
            ap,matched_cut=cfar.prefix_metrics(raw,target)
            cut=early_point["threshold"]
            support_cut=min(v[0] for rows in raw.values() for v in rows)
            locked=score.snapshot(raw,cut,n,a)
            table[arm]={"locked":locked,"candidate_ranking_ap":ap,
                        "hindsight_equal_original_locked_hits":score.snapshot(raw,matched_cut,n,a),
                        "hindsight_at_area_budget":score.snapshot(raw,score.summarize(raw,n,a)["area"],n,a),
                        "shared_candidate_pool_maximum":score.snapshot(raw,support_cut,n,a)}
        scored[scope]={"true_common":[int(np.isfinite(v[2]).all(1).sum()) for v in frames.values()],"methods":table}
        print(scope,{k:(v["locked"]["tp"],v["locked"]["fp"]) for k,v in table.items()},flush=True)
    engine.save(output/"matched_local_results.json",{"lock_sha256":lock_sha,"scopes":scored,
                            "no_new_raw_written":True,"formal_confirmation_scored":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--out",type=Path,default=HERE)
    args=cli.parse_args()
    sys.path[:0]=[str(args.project/n) for n in ("tools_local","power_rd_projection","")]
    run(args.data,args.project,args.out)
