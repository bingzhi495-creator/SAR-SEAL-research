"""Fit one bounded archival penalty and its shuffled control, then rank every original RD candidate."""
from collections import Counter,defaultdict
import argparse
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit,logit

from extension import DAYS,NEW,CACHE,PROJECT,HERE,HARD,evidence,read,save,coordinates,Transformer
from analyze import operating,at
from score_ground import curve,mark_scene

NAMES=("original","aligned","shuffled")


def dataset(day):
    _,_,area,charts,points,truth=evidence(day,True)
    scores=np.array([s for s,_,_ in points])
    if day in NEW:
        epsg=read(CACHE/("inventory_"+day+".json"))["epsg"]
        src=CACHE/("measured_"+day+".npz")
    else:
        epsg=read(PROJECT/"teacher_cohort_overlap/private"/day/"official/image.json")["epsg"]
        src=HARD/"private"/("measured_exact_"+day+".npz")
    conv=Transformer.from_crs(4326,epsg,always_xy=True)
    east,north=coordinates([p for _,p,_ in points],conv)
    size=len(truth)
    with np.load(src,allow_pickle=False) as hist:
        where=slice(size,size+len(points))
        assert np.array_equal(east,hist["east"][where]) and np.array_equal(north,hist["north"][where])
        ref,candidate,lattice=np.split(hist["contrast"],[size,size+len(points)])
    values=np.clip((candidate-8.)/8.,0,3)
    supported=np.isfinite(values)
    values[~supported]=0.
    control=values.copy()
    order=np.flatnonzero(supported)
    order=order[np.argsort(scores[order],kind="stable")]
    rng=np.random.default_rng(43)
    for group in np.array_split(order,10):
        if len(group)>1:control[group]=values[rng.permutation(group)]
    features={"original":np.zeros_like(values),"aligned":values,"shuffled":control}
    coverage=dict(day=day,charts=charts,area_km2=area,all_water_calls=len(points),archive_supported_calls=int(supported.sum()),
                  sea_lattice_1000m=len(lattice),sea_lattice_supported=int(np.isfinite(lattice).sum()),
                  supported_references_by_role=dict(Counter(k for (k,_),h in zip(truth,ref) if np.isfinite(h))))
    return area,points,truth,scores,features,supported,coverage


def examples(truth,points,scores,supported):
    tree=cKDTree(np.stack([p for _,p,_ in points]))
    labels=defaultdict(set)
    missing=Counter()
    for role,position in truth:
        if role not in ("ship","nonship"):continue
        near=[i for i in tree.query_ball_point(position,200) if supported[i]]
        if near:
            i=min(near,key=lambda j:(-scores[j],j))
            labels[i].add(role)
        else:missing[role]+=1
    idx=np.array([i for i in sorted(labels) if len(labels[i])==1])
    y=np.array([float("ship" in labels[i]) for i in idx])
    assert len(np.unique(y))==2
    return idx,y,dict(eligible_unique_examples=len(idx),reference_classes=dict(Counter("ship" if v else "nonship" for v in y)),
        references_no_supported_candidate=dict(missing),conflicting_shared_candidates=sum(len(s)>1 for s in labels.values()))


def fitted(scores,h,y):
    params=np.zeros(2)
    m=np.zeros(2)
    v=np.zeros(2)
    z=logit(np.clip(scores,1e-7,1-1e-7))
    sample=np.where(y==1,.5/y.sum(),.5/(len(y)-y.sum()))
    for step in range(1,129):
        diff=(expit(z+params[0]-params[1]*h)-y)*sample
        g=np.array([diff.sum(),-np.dot(diff,h)+.01*params[1]])
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        params-=.05*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
        params[1]=max(0.,params[1])
    return dict(training_intercept=float(params[0]),deployed_penalty_strength=float(params[1]),optimizer_steps=128)


def rerank(points,scores,h,weight):
    out=scores.copy()
    changed=(h>0)&(weight>0)&(scores>0)&(scores<1)
    out[changed]=expit(logit(scores[changed])-weight*h[changed])
    if not np.all(out<=scores+1e-15):raise ValueError("Historical penalty increased an original score")
    return [(float(v),p,k) for v,(_,p,k) in zip(out,points)]


def point_for_hit(series,hits):
    return next((r for r in series if r["tp"]>=hits),None) if hits>0 else None


def execute(day):
    area,points,truth,scores,features,support,coverage=dataset(day)
    n=sum(k=="ship" for k,_ in truth)
    train=day==DAYS[0]
    locked_file=HERE/"locked.json"
    frozen={} if train else read(locked_file)
    if train:
        idx,y,info=examples(truth,points,scores,support)
        frozen=dict(day=day,reference_examples=info,source="historical 7/19 grouped reference; three matched optimizer schedules",
                    fit={name:fitted(scores[idx],features[name][idx],y) for name in NAMES},cuts={})
    out=dict(coverage=coverage,reference_counts=dict(Counter(k for k,_ in truth)),benchmark_density_is_operational=False,models={})
    raw_strict_hits=None
    for name in NAMES:
        weight=frozen["fit"][name]["deployed_penalty_strength"]
        ranked=rerank(points,scores,features[name],weight)
        marks,num=mark_scene(truth,ranked)
        series=curve(marks,n,area)
        all_perf=operating(marks,n,area)
        if train:
            p60=next((r for r in series if r["recall"]>=.6),None)
            v=all_perf["posthoc_strict"]
            frozen["cuts"][name]=dict(first60=p60["threshold"] if p60 else None,strict=v["threshold"] if v else None)
        fixed={key:at(marks,n,area,c) for key,c in frozen["cuts"][name].items()}
        if name=="original":raw_strict_hits=fixed["strict"]["tp"] if fixed["strict"] else 0
        out["models"][name]=dict(locked_source_thresholds=fixed,AP=all_perf["AP"],posthoc_first80=all_perf["posthoc_first_80"],
            first_reaches_same_original_strict_hits=point_for_hit(series,raw_strict_hits),all_candidates=all_perf["all_candidates"],
            cross_chart_merges=num,emitted_water_candidates=len(ranked),positive_archive_adjustments=int(sum(v<s for (v,_,_),s in zip(ranked,scores))),
            posthoc_highest_recall_within_external_budgets=all_perf["posthoc_strict"])
    if train:
        if locked_file.exists() and read(locked_file)!=frozen:raise ValueError("Source-only fit or threshold failed to reproduce")
        save(locked_file,frozen)
    save(HERE/("score_"+day+".json"),out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day",choices=DAYS)
    execute(p.parse_args().day)
