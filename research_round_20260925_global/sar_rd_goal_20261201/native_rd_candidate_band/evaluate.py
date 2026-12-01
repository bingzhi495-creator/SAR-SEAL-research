"""Evaluate nominal, reflected and within-chart shuffled range readouts against fixed sea proposals."""
import argparse
from collections import Counter,defaultdict
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit

from bands import HERE,DAYS,WIDTHS,write
sys.path.insert(0,str(HERE.parent/"weak_background_chart_rerank"))
from replay import references


def left_edge(col,width):
    return np.floor((col+.5)/32-width/2+.5).astype(int).clip(0,16-width)


def evidence(data,day,scope):
    cache=data/HERE.name
    with np.load(cache/f"{day}_{scope}_columns.npz") as f:source,col=f["source"],f["col"]
    with np.load(data/"native_rd_chart_rerank/derived"/f"{day}_{scope}_scores.npz") as f: base=f["base"]
    good=source>=0
    idx=source[good]
    shuffle=np.arange(len(idx))
    rng=np.random.default_rng(int(day)+14531)
    for chart in np.unique(idx):
        loc=np.flatnonzero(idx==chart)
        shuffle[loc]=rng.permutation(loc)
    assert np.array_equal(idx,idx[shuffle])
    with np.load(cache/f"{day}_bands.npz") as band:
        whole=logit(band["width_16"][idx,0].mean(1))
        a={"base":np.zeros(len(idx)),"whole":whole}
        for w in WIDTHS:
            probs=band[f"width_{w}"].mean(axis=2)
            direct=logit(probs[idx,left_edge(col[good],w)])
            opposite=logit(probs[idx,left_edge(511-col[good],w)])
            for label,vals in (("registered",direct),("reflected",opposite),("shuffled",direct[shuffle])):
                a[f"{w}_{label}_difference"]=vals-whole
                if w==4:
                    a[f"{w}_{label}_raw"]=vals
    scores={}
    for name,adj in a.items():
        assert np.isfinite(adj).all()
        v=base[:,0].astype("f8",copy=True)
        v[good]+=adj
        scores[name]=v
    return base,source,scores


def diagnostics(day,scope,coords,source,scores,mark,refs,aff,inv):
    # Keep a single existing locked level of reports and fix the original reference assignments for this diagnostic.
    previous=HERE.parent/"weak_background_chart_rerank/thresholds.json"
    import json
    cut=json.loads(previous.read_bytes())["locks"]["base"]["cal_recall80"]
    positive=coords[:,0]>=cut
    roles=np.asarray([r for _,r in mark(coords[positive],refs,aff,inv)])
    owners=source[positive]
    counts=defaultdict(lambda:[0,0.,0])
    for j in np.unique(owners[owners>=0]):
        within=owners==j
        pos=within&(roles=="tp")
        neg=within&(roles=="explicit_nonship")
        pairs=int(pos.sum()*neg.sum())
        if not pairs:continue
        for name,s in scores.items():
            local=s[positive]-scores["base"][positive]
            v=local[pos,None]-local[neg]
            v[np.abs(v)<1e-12]=0.  # Ties can differ by one ulp after adding/subtracting ground scores.
            counts[name][0]+=pairs
            counts[name][1]+=float((v>0).sum()+.5*(v==0).sum())
            counts[name][2]+=1
    return {k:dict(pairs=v[0],correct_plus_half_ties=v[1],distinct_comparable_charts=v[2]) for k,v in counts.items()}


def run_experiment(project,data,stage,dest,reader,baselines,primary,rivals):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    from run import get
    old.prior.scan.geolibs()
    from assess import reference_sets,mark,summaries,perf
    from grid import common
    late=stage=="evaluate"
    oldfile="results.json" if late else "thresholds.json"
    prev=get(HERE.parent/"weak_background_chart_rerank"/oldfile)
    lockfile=dest/"thresholds.json"
    locks=get(lockfile)["locks"] if late else {}
    counts=defaultdict(lambda:[0,0.]);rows=defaultdict(lambda:defaultdict(list));daily={};checks={}
    for d in (DAYS[2:] if late else DAYS[:2]):
        scopes,aff,inv=references(d,data,old,reference_sets,common,get)
        for scope,(refs,area) in scopes.items():
            stem=f"{d}_{scope}"
            n=sum(k=="ship" for k,_ in refs)
            counts[scope][0]+=n;counts[scope][1]+=area
            base,src,scores=reader(data,d,scope)
            if late:checks[stem]=diagnostics(d,scope,base,src,scores,mark,refs,aff,inv)
            per={}
            for arm,s in scores.items():
                order=np.argsort(-s,kind="stable")
                table=np.column_stack((s[order],base[order,1:]))
                marks=mark(table,refs,aff,inv)
                rows[scope][arm].extend(marks)
                if late:
                    per[arm]=summaries(marks,n,area,locks[arm])
                    old.check_rank(marks,n,per[arm])
            daily[stem]=dict(ships=n,area_km2=area,models=per) if late else dict(ships=n,area_km2=area)
    pooled={}
    for scope,arms in rows.items():
        n,area=counts[scope]
        reports={}
        for arm,marks in arms.items():
            marks.sort(key=lambda q:-q[0])
            if not late:locks[arm]=perf(marks,n,area)[0]
            reports[arm]=summaries(marks,n,area,locks[arm])
            old.check_rank(marks,n,reports[arm])
        for arm,earlier in baselines:
            assert reports[arm]==prev["pooled"][scope]["models"][earlier]
        pooled[scope]=dict(ships=n,area_km2=area,budget=int(area//1000),models=reports)
    if late:
        ok={}
        for scope,v in pooled.items():
            metric=lambda name:v["models"][name]["ranking"]["first_group_at_recall80"]["fp"]
            ok[scope]=all(metric(primary)<metric(c) for c in rivals)
        write(dest/"results.json",dict(daily=daily,pooled=pooled,primary_criterion=ok,formal_confirmation_scored=False,
            locked_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest(),within_chart_diagnostics=checks))
    else:
        write(lockfile,dict(daily=daily,pooled=pooled,locks=locks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"));p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args()
    run_experiment(a.project,a.data,a.stage,HERE,evidence,(("base","base"),("whole","empty_paired")),
                   "4_registered_difference",("base","4_shuffled_difference"))
