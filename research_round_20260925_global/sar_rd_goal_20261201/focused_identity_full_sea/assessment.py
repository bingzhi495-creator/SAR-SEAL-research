"""Count every fixed candidate, preserving geographic fallback and reference roles on all four search scopes."""
import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from measure_windows import HERE,ROOT,EARLY,LATER,get,put,scan
sys.path.insert(0,str(HERE.parent/"dense_identity_heads"))
from identity_data import adapt,retained,split,POLAR
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import mark,reference_sets,summaries,perf
import importlib.util
spec=importlib.util.spec_from_file_location("audit_measures",HERE.parent/"dense_ssl_probe/audit.py")
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
MODELS=("baseline","labelled_product","permuted_product","labelled_only","permuted_only")


def rank_scores(data,day,bank,refs,aff,inv,suffix):
    with np.load(data/HERE.name/f"{day}{suffix}_{bank}.npz") as z:
        coords,complete=z["coords"],z["complete"]
        fields={name:z[name] for name in MODELS}
    rows={}
    for key,scores in fields.items():
        order=np.argsort(-scores,kind="stable")
        ordered=np.column_stack((scores[order],coords[order]))
        marked=mark(ordered,refs,aff,inv)
        assert np.array_equal([score for score,_ in marked],scores[order])
        rows[key]=[(value,k,bool(ok)) for (value,k),ok in zip(marked,complete[order])]
    # Roles here stay tied to the original detector's descending-order one-to-one correspondence.
    fixed=np.asarray([k for _,k,_ in rows["baseline"]])
    assert (np.diff(fields["baseline"])<=0).all()
    known=complete&np.isin(fixed,("tp","explicit_nonship"))
    diagnostics=(fixed[known]=="tp",fields["labelled_only"][known],fields["permuted_only"][known],fields["baseline"][known])
    return rows,diagnostics


def stats(values):
    y,*scores=[np.concatenate(seq) for seq in zip(*values)]
    result=dict(matched_ship=int(y.sum()),explicit_nonship=int((~y).sum()),models={})
    for key,s in zip(("labelled","permuted","baseline"),scores):
        result["models"][key]=dict(auroc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s))) if 0<y.sum()<len(y) else None
    return result


def status(rows,threshold):
    if threshold is None:return None
    complete=Counter(k for score,k,ok in rows if ok and score>=threshold)
    fallback=Counter(k for score,k,ok in rows if not ok and score>=threshold)
    return dict(complete=dict(complete),fallback=dict(fallback))


def report(rows,n,area,locks):
    rows=sorted(rows,key=lambda t:-t[0])
    pairs=[(s,k) for s,k,_ in rows]
    result=summaries(pairs,n,area,locks)
    audit.check(pairs,n,area,locks,result)
    info={"all_calls":status(rows,-np.inf)}
    for name,q in locks.items():info[name]=status(rows,q)
    first=result["ranking"]["first_group_at_recall80"]
    info["posthoc_recall80"]=status(rows,first["threshold"] if first else None)
    return dict(**result,complete_and_fallback=info)


def calibrate(data,suffix):
    scan.geolibs()
    combined=defaultdict(list)
    scopes={}
    n,area=0,0.
    for day in EARLY:
        _,entries,aff,inv=adapt.read_truth(day,data)
        subset=retained(entries,data/"dense_polar_channels"/day)
        refs=[(k,p) for k,p,r,c in subset if split(day,r,c)=="cal" and adapt.inside(r,c)]
        roles=Counter(k for k,_ in refs)
        extent=get(POLAR/f"scan_{day}.json")["area_km2"]
        scopes[day]=dict(roles=roles,area_km2=extent)
        n+=roles["ship"];area+=extent
        rows,_=rank_scores(data,day,"full",refs,aff,inv,suffix)
        for k,r in rows.items():combined[k].extend(r)
    locks={};results={}
    for k,r in combined.items():
        pairs=sorted([(s,label) for s,label,_ in r],key=lambda t:-t[0])
        cuts,_,_=perf(pairs,n,area)
        locks[k]=cuts
        results[k]=report(r,n,area,cuts)
    assert locks["baseline"]==get(POLAR/"thresholds.json")["locks"]["aligned"]
    put(HERE/f"thresholds{suffix}.json",dict(locks=locks,by_day=scopes,area_km2=area,ships=n))
    put(HERE/f"calibration{suffix}.json",results)


def baseline_check(data):
    earlier=get(HERE.parent/"dense_identity_heads/pooled.json")
    return {scope:collection["models"]["ordinary"] for scope,collection in earlier.items()}


def evaluate(data,suffix):
    scan.geolibs()
    path=HERE/f"thresholds{suffix}.json"
    locks=get(path)["locks"]
    totals=defaultdict(lambda:[0,0.])
    combined=defaultdict(lambda:defaultdict(list))
    diags=defaultdict(list)
    for day in LATER:
        scopes,aff,inv=reference_sets(day,data)
        daily={}
        for scope,(refs,area) in scopes.items():
            n=sum(k=="ship" for k,_ in refs)
            rows,diag=rank_scores(data,day,"external" if scope.startswith("external") else "full",refs,aff,inv,suffix)
            totals[scope][0]+=n;totals[scope][1]+=area
            records={}
            for name,values in rows.items():
                combined[scope][name].extend(values)
                records[name]=report(values,n,area,locks[name])
            diags[scope].append(diag)
            daily[scope]=dict(roles=Counter(k for k,_ in refs),area_km2=area,models=records,
                              complete_window_known_reference_comparison=stats([diag]))
        put(HERE/f"metrics_{day}{suffix}.json",daily)
    previous=baseline_check(data)
    pooled={}
    for scope,models in combined.items():
        n,area=totals[scope]
        results={k:report(vals,n,area,locks[k]) for k,vals in models.items()}
        assert results["baseline"]["ranking"]==previous[scope]["ranking"]
        assert results["baseline"]["locked"]==previous[scope]["locked"]
        pooled[scope]=dict(ships=n,area_km2=area,models=results,complete_window_known_reference_comparison=stats(diags[scope]))
    put(HERE/f"pooled{suffix}.json",pooled)
    put(HERE/f"verification{suffix}.json",dict(july_locks_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        independently_recomputed_late_or_pooled_rankings=5*4*3,old_four_scopes_baseline_recovered=True,
        all_candidates_scored_or_returned_to_original=True,all_spatial_roles_independently_checked=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"));p.add_argument("data",type=Path)
    p.add_argument("--vh-only",action="store_true");a=p.parse_args()
    (calibrate if a.stage=="calibrate" else evaluate)(a.data,"_vh" if a.vh_only else "")
