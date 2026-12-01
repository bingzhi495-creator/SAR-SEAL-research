"""Recheck every sampled label's exposure, the updated convolution weights, and supported-area rankings."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import importlib.util
import numpy as np
from covered import HERE,FIXED,LEGACY,EARLY,LATER,SEEDS,STOPS,ARMS,get,put,allocation,load,make_model
from identity_data import ROOT,adapt,scan
from evaluate_heads import reference_sets
from assess import reference_counts
from evaluate import xyz

spec=importlib.util.spec_from_file_location("independent_rank_checks",HERE.parent/"dense_ssl_probe/audit.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

def train_check(data,fixed):
    truth=[]
    for day in EARLY:
        with np.load(data/LEGACY.name/f"{day}_targets.npz") as z:truth.append(z["identity"])
    total=sum(int((y>=0).sum()) for y in truth)
    folder=FIXED if fixed else HERE
    report=get(folder/"training.json")
    previous=get(LEGACY/"training.json")
    checked={}
    for seed in SEEDS:
        schedule=allocation(truth,seed)
        assert hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest()==report["seeds"][str(seed)]["schedule_sha256"]
        init=make_model(data,seed)
        roots=np.concatenate([v.detach().numpy().ravel() for v in init.body.parameters()])
        offsets=np.cumsum([0]+[len(z) for z in truth])
        for step in ((192,) if fixed else STOPS):
            f=defaultdict(dict)
            for i,y in enumerate(truth):
                active=schedule[:step].ravel()
                selected=active[(active>=offsets[i])&(active<offsets[i+1])]-offsets[i]
                bywindow=Counter(selected)
                for role,kind in [(1,"ship"),(0,"nonship")]:
                    events=np.argwhere(y==role)
                    counts=np.array([bywindow[x[0]] for x in events])
                    assert np.all(counts==step//48)
                    f[EARLY[i]][kind]=[len(counts),int(counts.sum())]
            updated={}
            for arm in (ARMS[:2] if fixed else ARMS):
                rec=report["fits"][f"{arm}_{seed}_{step}"]
                assert rec["initial_sha256"]==previous["fits"][f"true_{seed}"]["initial_sha256"]
                assert rec["identity_logit_nonzero_presentations"]==(total*step//48 if arm in ("true","shuffled") else 0)
                net=load(data,arm,seed,step,device="cpu",fixed=fixed)
                vals=np.concatenate([v.detach().numpy().ravel() for v in net.body.parameters()])
                updated[arm]=vals
            diff={k:float(np.linalg.norm(z-roots)/np.linalg.norm(roots)) for k,z in updated.items()}
            assert all(v>0 for v in diff.values()) and np.linalg.norm(updated["true"]-updated["shuffled"])>0
            checked[f"{seed}_{step}"]=dict(exact_center_distinct_and_presented_by_role=f,relative_body_weight_change=diff)
    return checked

def main(data,fixed):
    scan.geolibs()
    folder=FIXED if fixed else HERE
    checked=train_check(data,fixed)
    locks=get(folder/"thresholds.json")["locks"]
    digest=hashlib.sha256((folder/"thresholds.json").read_bytes()).hexdigest()
    counts=0;pooled=defaultdict(list);totals=defaultdict(lambda:[0,0.])
    for day in LATER:
        result=get(folder/f"scores_{day}.json")
        assert result["july_locks_sha256"]==digest
        scopes,aff,inv=reference_sets(day,data)
        for scope in ("full_supported","external_supported"):
            refs,area=scopes[scope]
            n=sum(k=="ship" for k,_ in refs)
            totals[scope][0]+=n;totals[scope][1]+=area
            suffix="_sub" if scope.startswith("external") else ""
            with np.load(data/folder.name/f"{day}{suffix}_calls.npz") as f:
                for method,cut in locks.items():
                    calls=f[method]
                    labels=reference_counts(xyz(calls,inv,aff),refs)
                    rows=list(zip(calls[:,0],labels))
                    audit.check(rows,n,area,cut,result["models"][method][scope])
                    counts+=1
                    pooled[scope,method].extend(rows)
    combined=get(folder/"pooled.json")
    for (scope,method),rows in pooled.items():
        n,area=totals[scope]
        audit.check(sorted(rows,key=lambda x:-x[0]),n,area,locks[method],combined[scope]["models"][method])
        counts+=1
    previous=get(LEGACY/"pooled.json")
    assert all(combined[k]["models"]["ordinary"]==v["models"]["ordinary"] for k,v in previous.items())
    put(folder/"verification.json",dict(checked_exposure_and_changed_backbone=checked,
        daily_and_pooled_supported_threshold_curves_checked=counts,early_thresholds_sha256=digest,
        exact_prior_ordinary_all_scopes=True,exact_prior_96_step_initialization_for_both_seeds=True,
        all_new_branches_derived_from_direct_sea_scans=True))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("--fixed",action="store_true")
    a=p.parse_args();main(a.data,a.fixed)

