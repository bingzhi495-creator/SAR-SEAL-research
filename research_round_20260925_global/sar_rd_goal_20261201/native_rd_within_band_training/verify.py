"""Independently form in-chart differences, check the fitted convex objective and replay the sea curves."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
from pathlib import Path
import os
import sys

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

HERE=Path(__file__).resolve().parent
fit_spec=importlib.util.spec_from_file_location("local_pairwise_fits",HERE/"experiment.py")
fit=importlib.util.module_from_spec(fit_spec)
fit_spec.loader.exec_module(fit)
SEEDS,READOUT,OLD,directions,model=fit.SEEDS,fit.READOUT,fit.OLD,fit.directions,fit.model

spec=importlib.util.spec_from_file_location("band_independent_scorer",HERE.parent/"native_rd_candidate_band/verify.py")
geo=importlib.util.module_from_spec(spec)
spec.loader.exec_module(geo)


def fit_audit(project,data):
    keys,days,_,s,r=model.early(data)
    cls,_=model.band_classes(keys,project)
    pos=cls[:,:,None]==2
    wts=[]; kinds=[]; rows=[]
    for code in (1,0):
        admissible=pos & (cls[:,None,:]==code)
        idx=np.column_stack(np.where(admissible))
        counts=admissible.sum((1,2))
        weights=len(keys)/2/(counts>0).sum()/counts[idx[:,0]]
        rows.extend(idx);wts.extend(weights);kinds.extend([code]*len(idx))
    i,a,b=np.asarray(rows).T
    wts,kinds=np.asarray(wts),np.asarray(kinds)
    assert len(set(zip(i,a,b)))==10544
    residuals=[]
    for seed,net in zip(SEEDS,model.load_weights(data/"native_rd_empty_training","empty")):
        flipped=directions(np.c_[i,a,b],kinds,days,seed)
        with np.load(data/model.HERE.name/f"seed_{seed}.npz") as state,np.load(data/HERE.name/f"head_{seed}.npz") as out:
            for domain,images,scale in (("source",s,"sd_s"),("target",r,"sd_r")):
                feature=model.features(images,net)
                # Subtraction before normalization cancels the common mean.
                diff=(feature[i,a]-feature[i,b])/state[scale]
                for head in out.files:
                    if not head.startswith(domain+"_"):
                        continue
                    suffix=head[len(domain)+1:]
                    use=(kinds==1) if suffix=="named" else (kinds==0) if suffix=="unregistered" else np.ones(len(wts),bool)
                    m=out[head]
                    v=diff[use]*(flipped[use,None] if suffix=="random" else 1)
                    prob=expit(-v@m)
                    gradient=m-np.sum((wts[use]*len(keys)/wts[use].sum()*prob)[:,None]*v,axis=0)
                    residuals.append(float(np.linalg.norm(gradient)))
    assert len(residuals)==18 and max(residuals)<.002
    return dict(unique_ordered_pairs=len(rows),independent_gradient_checks=len(residuals),
                max_gradient_l2=max(residuals))


def main(project,data):
    train=fit_audit(project,data)
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    old.prior.scan.geolibs()
    from assess import reference_sets
    locks=geo.read(HERE/"thresholds.json"); held=geo.read(HERE/"results.json")
    assert held["locked_sha256"]==hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()
    stored_old=geo.read(model.HERE/"results.json"); old_cal=geo.read(model.HERE/"thresholds.json")
    assert locks["locks"][OLD]==old_cal["locks"]["paired"]
    for scope in ("full","sub"):
        assert held["pooled"][scope]["models"][OLD]==stored_old["pooled"][scope]["models"]["paired"]
        assert held["pooled"][scope]["models"]["base"]==stored_old["pooled"][scope]["models"]["base"]
    curves=defaultdict(lambda:defaultdict(list));sizes=defaultdict(lambda:defaultdict(list))
    checked=0; pair_counts={}
    for day in model.DAYS:
        early=day in model.DAYS[:2]
        if early:
            _,entries,aff,inv=old.adapt.read_truth(day,data)
            valid=old.retained(entries,data/"dense_polar_channels"/day)
            scopes={"cal":([(k,p) for k,p,r,c in valid if old.split(day,r,c)=="cal" and old.adapt.inside(r,c)],locks["daily"][day+"_cal"]["area_km2"])}
        else:
            ss,aff,inv=reference_sets(day,data)
            scopes={"full":ss["full_supported"],"sub":ss["external_supported"]}
        for scope,(refs,area) in scopes.items():
            stem=day+"_"+scope
            with np.load(data/"native_rd_candidate_band"/(stem+"_columns.npz")) as f:
                chart,col=f["source"],f["col"]
            with np.load(data/"native_rd_chart_rerank/derived"/(stem+"_scores.npz")) as f:
                base=f["base"]
            xy=np.column_stack(inv.transform(*(aff*(base[:,2]+.5,base[:,1]+.5))))
            near,roles=geo.neighbors(xy,refs);n=roles.count("ship")
            ok=chart>=0
            begin=geo.closest_start(col[ok],4)
            rng=np.random.Generator(np.random.PCG64(int(day)+14531))
            loc=np.arange(ok.sum());sel=chart[ok]
            for chart_id in np.unique(sel):
                indices=np.where(sel==chart_id)[0];loc[indices]=rng.permutation(indices)
            assert np.array_equal(sel[loc],sel) and len(np.unique(loc))==len(loc)
            adj={"base":np.zeros(len(chart))}
            with np.load(data/HERE.name/(day+"_scores.npz")) as bank:
                for arm in (*READOUT,OLD):
                    v=bank[arm]
                    bias=v[sel,begin] - np.sum(v[sel],axis=1)/13
                    for label,q in ((arm,bias),(arm+"_shuffled",bias[loc])):
                        values=np.zeros(len(chart));values[ok]=q;adj[label]=values
                    if not early:
                        sizes[scope][arm].append(bias)
            base_kinds=geo.mark(base[:,0],near,roles)
            fixed=base[:,0]>=locks["locks"]["base"]["cal_recall80"]
            for arm,delta in adj.items():
                s=base[:,0].astype("f8")+delta
                kind=base_kinds if arm=="base" else geo.mark(s,near,roles)
                curves[scope][arm].append((s,kind))
                if not early:
                    expected=held["daily"][stem]["models"][arm]
                    geo.curve([(s,kind)],n,area,expected,locks["locks"][arm])
                    pairs=geo.chart_pairs(base_kinds,fixed,chart,delta)
                    ref=held["within_chart_diagnostics"][stem].get(arm,dict(pairs=0,correct_plus_half_ties=0,distinct_comparable_charts=0))
                    assert pairs==ref
                    if arm=="paired":
                        pair_counts[stem]=pairs
                    checked+=1
    combined=0
    for scope,arms in curves.items():
        expected=(locks if scope=="cal" else held)["pooled"][scope]
        for arm,rows in arms.items():
            geo.curve(rows,expected["ships"],expected["area_km2"],expected["models"][arm],locks["locks"][arm],cal=scope=="cal")
            combined+=1
    correction={}
    for scope,arms in sizes.items():
        correction[scope]={}
        for arm,values in arms.items():
            x=np.concatenate(values)
            correction[scope][arm]=dict(median_abs=float(np.median(abs(x))),
                p90_abs=float(np.quantile(abs(x),.90)),max_abs=float(abs(x).max()))
    model.write(HERE/"verification.json",dict(fit=train,daily_curves_and_same_chart_comparisons=checked,
        pooled_curves_or_threshold_sets=combined,locked_file_binding=True,original_and_old_head_match_exactly=True,
        fixed_set_same_chart_pairs=pair_counts,posthoc_correction_sizes=correction))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        main(a.project,a.data)
