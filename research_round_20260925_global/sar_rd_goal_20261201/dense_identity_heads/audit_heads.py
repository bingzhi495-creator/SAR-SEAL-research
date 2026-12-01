"""Check actual identity exposure and all daily/pooled rankings without reusing the metric implementation."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import importlib.util
import sys
import numpy as np
from identity_data import HERE,ROOT,EARLY,LATER,SEEDS,adapt,get,put,scan,schedule,shuffle_labels
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import reference_sets,reference_counts
from evaluate import xyz

spec=importlib.util.spec_from_file_location("rank_sanity",HERE.parent/"dense_ssl_probe/audit.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def exposure(data):
    truth=[]
    counts=[]
    for day in EARLY:
        with np.load(data/HERE.name/f"{day}_targets.npz") as f:
            truth.append(f["identity"])
        with np.load(data/"dense_polar_channels"/f"{day}_patches.npz") as f:
            counts.append(((f["target"]==1)&f["mask"]).sum((1,2)))
    ids=np.concatenate(truth)
    fits=get(HERE/"training.json")
    union=np.zeros(len(ids),bool)
    per_seed={}
    for seed in SEEDS:
        selected,digest=schedule(counts,seed)
        shuffled,_=shuffle_labels(ids,selected,len(truth[0]),seed)
        seen=np.zeros(len(ids),bool)
        seen[selected.ravel()]=True
        union|=seen
        total=0
        per_seed[seed]={}
        for d,day in enumerate(EARLY):
            s=0 if d==0 else len(truth[0])
            ix=selected[(selected>=s)&(selected<s+len(truth[d]))]
            records={}
            for k,role in ((1,"ship"),(0,"nonship")):
                orig=int((ids[ix]==k).sum())
                randomized=int((shuffled[ix]==k).sum())
                assert orig==randomized
                records[role]=dict(presented=orig,distinct=int((ids[np.unique(ix)]==k).sum()))
                total+=orig
            records["changed_exposures"]=int((ids[ix]!=shuffled[ix]).sum())
            per_seed[seed][day]=records
        for arm in ("true","shuffled","center"):
            entry=fits["fits"][f"{arm}_{seed}"]
            assert total==entry["object_center_exposure"] and entry["schedule_sha256"]==digest
    result={}
    for day,offset,original in zip(EARLY,(0,len(truth[0])),truth):
        chosen=original[union[offset:offset+len(original)]]
        result[day]={k:dict(available=int((original==v).sum()),seen_either_seed=int((chosen==v).sum()))
                     for k,v in (("ship",1),("nonship",0))}
    return dict(per_seed=per_seed,training_centers_seen_either_seed=result)


def main(data):
    scan.geolibs()
    exp=exposure(data)
    lockfile=HERE/"thresholds.json"
    locks=get(lockfile)["locks"]
    nchecks=0
    totals=defaultdict(lambda:[0,0.])
    combined=defaultdict(list)
    for day in LATER:
        report=get(HERE/f"scores_{day}.json")
        assert hashlib.sha256(lockfile.read_bytes()).hexdigest()==report["july_locks_sha256"]
        scopes,aff,inv=reference_sets(day,data)
        for scope,(refs,area) in scopes.items():
            n=sum(k=="ship" for k,_ in refs)
            totals[scope][0]+=n;totals[scope][1]+=area
            suffix="_sub" if scope.startswith("external") else ""
            with np.load(data/HERE.name/f"{day}{suffix}_calls.npz") as calls:
                for key,cut in locks.items():
                    raw=calls[key]
                    labels=reference_counts(xyz(raw,inv,aff),refs)
                    rows=list(zip(raw[:,0],labels))
                    audit.check(rows,n,area,cut,report["models"][key][scope])
                    combined[scope,key].extend(rows)
                    nchecks+=1
    pooled=get(HERE/"pooled.json")
    for (scope,key),rows in combined.items():
        n,area=totals[scope]
        audit.check(rows,n,area,locks[key],pooled[scope]["models"][key])
        nchecks+=1
    assert nchecks==156
    put(HERE/"verification.json",dict(checked_date_or_pooled_scope_and_model_combinations=nchecks,
         every_role_checked=True,all_tied_group_ap_oracle80_budget_and_frozen_cuts_checked=True,exposure=exp))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
