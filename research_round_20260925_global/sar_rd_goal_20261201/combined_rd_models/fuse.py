"""Freeze reciprocal-rank fusion and one operating point per criterion before applying the later day."""
import argparse
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from shapely.geometry import Point

from inputs import ROOT,OUT,TRAIN,TEST,streams,get_truth,map_scope,load,save,focused_path,Affine,Transformer
from score_ground import curve,mark_scene,metrics
from paired_detector.frontier import summarize


def fuse(two,region):
    box,raw=two["box"],two["r34"]
    bpos=np.array([p for _,p,_ in box]).reshape(-1,3)
    rpos=np.array([p for _,p,_ in raw]).reshape(-1,3)
    bscore=np.array([s for s,_,_ in box])
    rscore=np.array([s for s,_,_ in raw])
    bfrac=1/(60+rankdata(-bscore,method="min"))
    rfrac=1/(60+rankdata(-rscore,method="min"))
    tree=cKDTree(bpos)
    possible=[]
    for i,p in enumerate(rpos):
        for j in tree.query_ball_point(p,75):
            possible.append((float(np.linalg.norm(p-bpos[j])),-bscore[j],-rscore[i],i,j))
    used_r,used_b=set(),set()
    merged=[]
    suppressed=0
    for _,_,_,i,j in sorted(possible):
        if i in used_r or j in used_b:
            continue
        used_r.add(i)
        used_b.add(j)
        pos=rpos[i]+bpos[j]
        pos*=6371008.8/np.linalg.norm(pos)
        lon=np.degrees(np.arctan2(pos[1],pos[0]))
        lat=np.degrees(np.arctan2(pos[2],np.hypot(pos[0],pos[1])))
        if region.covers(Point(lon,lat)):
            merged.append((bfrac[j]+rfrac[i],pos,"union"))
        else:
            suppressed+=1
    for calls,fractions,used in ((raw,rfrac,used_r),(box,bfrac,used_b)):
        merged.extend((fractions[i],p,"union") for i,(_,p,_) in enumerate(calls) if i not in used)
    return sorted(merged,key=lambda q:-q[0]),dict(r34=len(raw),box=len(box),paired=len(used_r),
        pairs_whose_midpoint_exits_water=suppressed,total=len(merged))


def select(points):
    def f1(m):
        return 2*m["tp"]/(2*m["tp"]+m["fp"]+m["fn"])
    good=[m for m in points if m["precision"] is not None and m["precision"]>=.9 and m["fp_per_1000_km2"]<=1]
    strict=max(good,key=lambda m:(m["recall"],m["threshold"]),default=None)
    loose=next((m for m in points if m["recall"]>=.8),None)
    best=max(points,key=lambda m:(f1(m),m["threshold"]),default=None)
    return {k:m["threshold"] if m else None for k,m in (("strict",strict),("first80",loose),("best_f1",best))}


def fixed(marks,n,area,cut):
    if cut is None:
        return None
    return metrics(Counter(k for v,k in marks if v>=cut),n,area,cut)


def run(day):
    if day==TEST and not (OUT/"thresholds.json").exists():
        raise ValueError("The earlier-day work points have not been locked")
    methods=streams(day)
    _,region,area=map_scope(day)
    methods["rrf"],counts=fuse(methods,region)
    truths=get_truth(day)
    n=sum(k=="ship" for k,_ in truths)
    assert n==(146 if day==TRAIN else 154)
    rules={} if day==TRAIN else load(OUT/"thresholds.json")["models"]
    report=dict(day=day,area_km2=area,reference_roles=dict(Counter(k for k,_ in truths)),merging=counts,
                thresholds_determined_on=TRAIN,models={})
    loc=(OUT/"private"/day if day==TRAIN else ROOT/"teacher_direct_rd/private"/day)
    support=np.load(loc/"support.npy",mmap_mode="r")
    georef=load(focused_path(day)/"image.json")
    cart=np.array([p for _,p in truths])
    lon=np.degrees(np.arctan2(cart[:,1],cart[:,0]))
    lat=np.degrees(np.arctan2(cart[:,2],np.hypot(cart[:,0],cart[:,1])))
    projected=Transformer.from_crs(4326,georef["epsg"],always_xy=True).transform(lon,lat)
    col,row=(~Affine(*georef["affine"]))*projected
    has_support=support[np.floor(row).astype(int),np.floor(col).astype(int)]>0
    report["references_with_positive_dual_RD_at_centre"]=dict(Counter(truths[i][0] for i in np.flatnonzero(has_support)))
    for name,calls in methods.items():
        marks,merged=mark_scene(truths,calls)
        assert merged==0
        points=curve(marks,n,area)
        if day==TRAIN:
            rules[name]=select(points)
        series=summarize(marks,n,area)
        raw_ap=sum((p["tp"]-old)/n*p["precision"] for p,old in zip(points,[0]+[q["tp"] for q in points[:-1]])
                   if p["tp"]>old)
        records=dict(interpolated_AP=series["interpolated_ap"],all_candidates=points[-1],
            average_precision_without_interpolation=raw_ap,
            operating_points={k:fixed(marks,n,area,t) for k,t in rules[name].items()})
        if name=="box":
            prior=load(ROOT/"rolling_proposals/expanded/selection.json")["thresholds"]
            records["prior_July6_thresholds"]={k:fixed(marks,n,area,t) for k,t in prior.items()}
            src=load(ROOT/"teacher_cohort_overlap"/("score_official_"+day+".json"))["rd_only"]["previous_box"]
            assert all(records["prior_July6_thresholds"][k]==src[k]["score"] for k in prior)
        elif name=="r34":
            if day==TEST:
                originally=load(ROOT/"teacher_direct_rd/score_raw.json")["operating_points"]["author_vessel"]["original_domain"]
                assert all(points[-1][k]==originally[k] for k in ("tp","fp","fn","breakdown"))
        report["models"][name]=records
    if day==TRAIN:
        save(OUT/"thresholds.json",dict(calibration_day=TRAIN,tie_groups="indivisible",models=rules))
    save(OUT/("result_"+day+".json"),report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day",choices=(TRAIN,TEST))
    run(p.parse_args().day)
