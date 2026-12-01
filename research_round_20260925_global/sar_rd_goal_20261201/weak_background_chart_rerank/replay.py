"""Re-rank unchanged candidates and evaluate on the unchanged July and later historical sea masks."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import hashlib
import os
import sys
import numpy as np
from scipy.special import logit

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"native_rd_chart_rerank"
sys.path.insert(0,str(OLD))
from chart_scores import DAYS,write
from associate import derange
SOURCES=("original","empty","repeated_nonship")
SEEDS=(23,47,89)


def rerank(data,cache,day,scope):
    archive=data/"native_rd_chart_rerank"/"derived"
    with np.load(archive/f"{day}_{scope}_association.npz") as z:j=z["selected"]
    with np.load(archive/f"{day}_{scope}_scores.npz") as z:prior={k:z[k] for k in z.files}
    with np.load(cache/f"{day}_chart_scores.npz") as z:
        ok,sw=z["valid"],z["swath"]
        scores={src:z[src] for src in SOURCES}
    perm=derange(ok,sw,day)
    base=prior["base"]
    associated=j>=0
    assert np.all(ok[j[associated]]) and np.all(j[associated]!=perm[j[associated]])
    banks={"base":base}
    def combined(derived,idx,w):
        t=base.astype("f8",copy=True)
        proba=derived[idx[j[associated]]]
        assert np.all((proba>0)&(proba<1))
        t[associated,0]+=w*logit(proba)
        return t[np.argsort(-t[:,0],kind="stable")]
    direct=np.arange(len(sw))
    for src,mat in scores.items():
        p=mat.mean(1)
        for tag,idx,w in [("paired",direct,1.),("shuffled",perm,1.),("paired_half",direct,.5),("shuffled_half",perm,.5)]:
            key=src+"_"+tag
            banks[key]=combined(p,idx,w)
            if src=="original":assert np.array_equal(banks[key],prior[tag])
        if src=="empty":
            for i,seed in enumerate(SEEDS):
                banks[f"empty_seed{seed}"]=combined(mat[:,i],direct,1.)
    return banks


def references(day,data,old,reference_sets,common,get):
    tiles=data/"dense_polar_channels"/day
    if day in DAYS[:2]:
        _,entries,aff,inv=old.adapt.read_truth(day,data)
        valid=old.retained(entries,tiles)
        ref=[(k,p) for k,p,r,c in valid if old.split(day,r,c)=="cal" and old.adapt.inside(r,c)]
        return {"cal":(ref,get(old.HERE/f"scan_{day}.json")["area_km2"])},aff,inv
    scopes,aff,inv=reference_sets(day,data)
    full,_=scopes["full_supported"]
    forward=common(day)[-2]
    positions=[]
    for k,p in full:
        a,b,c=p
        lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
        col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
        positions.append((k,p,row,col))
    full=[(k,p) for k,p,_,_ in old.retained(positions,tiles)]
    return {"full":(full,get(old.BASE/f"grid_{day}.json")["area_km2"]),"sub":scopes["external_supported"]},aff,inv


def main(project,data,cache,stage):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    from run import get
    old.prior.scan.geolibs()
    from assess import reference_sets,mark,summaries,perf
    from grid import common
    late=stage=="late"
    file="results.json" if late else "thresholds.json"
    previous=get(OLD/file)
    lockpath=HERE/"thresholds.json"
    locks=get(lockpath)["locks"] if late else {}
    per_scope=defaultdict(lambda:defaultdict(list))
    totals=defaultdict(lambda:[0,0.])
    dates={};meta={};checks=0
    for day in (DAYS[2:] if late else DAYS[:2]):
        scopes,aff,inv=references(day,data,old,reference_sets,common,get)
        for scope,(refs,area) in scopes.items():
            ds=f"{day}_{scope}";roles=Counter(k for k,_ in refs)
            meta[ds]=dict(roles=roles,area_km2=area);n=roles["ship"]
            assert meta[ds]==previous["reference"][ds]
            totals[scope][0]+=n;totals[scope][1]+=area
            dates[ds]={}
            for arm,tab in rerank(data,cache,day,scope).items():
                marks=mark(tab,refs,aff,inv)
                per_scope[scope][arm].extend(marks)
                dates[ds][arm]=marks
    pooled={}
    for scope,routes in per_scope.items():
        n,area=totals[scope]
        pooled[scope]=dict(ships=n,area_km2=area,integer_extra_budget=int(area//1000),models={})
        for arm,allmarks in routes.items():
            allmarks.sort(key=lambda x:-x[0])
            if not late:locks[arm]=perf(allmarks,n,area)[0]
            saved=summaries(allmarks,n,area,locks[arm]);old.check_rank(allmarks,n,saved)
            pooled[scope]["models"][arm]=saved
            if arm=="base" or arm.startswith("original_"):
                assert previous["pooled"][scope]["models"][arm.removeprefix("original_")]==saved
                checks+=1
    daily={}
    for ds,routes in dates.items():
        daily[ds]={}
        n,area=meta[ds]["roles"]["ship"],meta[ds]["area_km2"]
        for arm,marks in routes.items():
            saved=summaries(marks,n,area,locks[arm]);old.check_rank(marks,n,saved)
            daily[ds][arm]=saved
            if arm=="base" or arm.startswith("original_"):
                assert previous["daily"][ds][arm.removeprefix("original_")]==saved
                checks+=1
    final=dict(reference=meta,original_exact_score_checks=checks,daily=daily,pooled=pooled)
    if not late:
        final["locks"]=locks
    else:
        final["calibration_sha256"]=hashlib.sha256(lockpath.read_bytes()).hexdigest()
        gate={}
        for scope,vals in pooled.items():
            m=vals["models"]
            miss=lambda arm:m[arm]["ranking"]["first_group_at_recall80"]["fp"]
            gate[scope]={k:miss("empty_paired")<miss(k) for k in ("base","original_paired","repeated_nonship_paired","empty_shuffled")}
        final.update(registered_comparisons=gate,registered_gate=all(all(s.values()) for s in gate.values()))
    write(HERE/file,final)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["cal","late"])
    for name in ["project","data","cache"]:parser.add_argument("--"+name,type=Path,required=True)
    main(**vars(parser.parse_args()))
