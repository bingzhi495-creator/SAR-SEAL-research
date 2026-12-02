"""Rescore fixed recent RD peaks with unlabeled scores from a genuinely earlier product."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC/"candidate_background_control"))
from fit_and_score import audit, get, xyz, evaluate_heads as core, OLD
sys.path.insert(0, str(PUBLIC/"within_scene_context"))
from context import masks

ARCHIVE = "20200719"
CAL = "20200724"
DATES = ("20200824","20200910")
SHIFTS = {"historical":0.,"east":600.,"west":-600.}
AREA_JULY = 897.4636


def save(file,values):
    (HERE/file).write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")


def grid(day):
    affine_type,*_=audit.scan.geolibs()
    if day in DATES:
        from assess import common
        values=common(day)
        return values[4]*affine_type.scale(2),values[-1]
    product=audit.scan.geometry(day)
    return product[5]*affine_type.scale(2),product[-1]


def calls(data,day,scope):
    suffix="_sub" if scope=="sub" else ""
    with np.load(data/OLD.name/f"{day}{suffix}_calls.npz",allow_pickle=False) as z:
        return z["ordinary"]


def archive(data,day=ARCHIVE):
    with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz",allow_pickle=False) as z:
        train=z["calls"]
    cal=calls(data,day,"full")
    earlier=np.vstack([train,cal])
    assert len(np.unique(earlier[:,1:],axis=0))==len(earlier)
    solid={**masks(data,day,"train"),**masks(data,day,"cal")}
    for _,row,col in earlier:
        r,c=int(row),int(col)
        r0,c0=(r//512)*512,(c//512)*512
        assert solid[r0,c0][r-r0,c-c0]
    aff,inv=grid(day)
    points=np.stack([v[1] for v in xyz(earlier,inv,aff)])
    return (earlier,cKDTree(points),solid,aff,inv),dict(
        selected_date=day,measured_sea_km2=sum(int(m.sum())*.0004 for m in solid.values()),
        candidates_train=len(train),candidates_calibration=len(cal),candidates_unique=len(earlier),
        geographic_guard_kept=True,labels_loaded=False)


def to_world(lon,lat):
    lo,la=np.deg2rad([lon,lat])
    return 6371008.8*np.column_stack((np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)))


def coverage(xy,aff,domain):
    col,row=np.floor(np.asarray((~aff)*xy)).astype(int)
    result=np.zeros(len(col),bool)
    checked=0
    for i,(r,c) in enumerate(zip(row,col)):
        r0,c0=(r//512)*512,(c//512)*512
        tile=domain.get((r0,c0))
        if tile is not None and r-r0<tile.shape[0] and c-c0<tile.shape[1]:
            result[i]=tile[r-r0,c-c0]
            checked+=1
    return result,checked


def make_scores(current, current_geo, background, threshold):
    aff0,from0=current_geo
    previous,tree,domain,aff,inv=background
    base=current[:,0]
    lon,lat=from0.transform(*(aff0*(current[:,2]+.5,current[:,1]+.5)))
    x,y=inv.transform(lon,lat,direction="INVERSE")
    lon0,lat0=inv.transform(x,y)
    assert np.max(np.abs(lon-lon0))<1e-8 and np.max(np.abs(lat-lat0))<1e-8
    admitted,local,probes={},{},{}
    for arm,dx in SHIFTS.items():
        admitted[arm],probes[arm]=coverage((x+dx,y),aff,domain)
        latlon=inv.transform(x+dx,y)
        points=to_world(*latlon)
        near=tree.query_ball_point(points,200.)
        strongest=np.array([previous[v,0].max() if v else -np.inf for v in near])
        local[arm]=np.clip((strongest-threshold)/1.25,0,1)
        for i in np.unique(np.linspace(0,len(current)-1,min(10,len(current)),dtype=int)):
            if len(near[i]):
                distance=np.linalg.norm(tree.data[near[i]]-points[i],axis=1)
                assert np.max(distance)<=200.+1e-8
    use=np.logical_and.reduce(list(admitted.values()))
    result={"ordinary":current}
    evidence={}
    for arm in SHIFTS:
        penalty=np.where(use,local[arm],0)
        final=base-penalty
        order=np.argsort(-final,kind="stable")
        result[arm]=np.column_stack((final[order],current[order,1:]))
        assert np.array_equal(result[arm][np.argsort(order),1:],current[:,1:])
        changes=penalty[penalty>0]
        evidence[arm]=dict(coverage_centered=int(admitted[arm].sum()),measured_tiles_at_query=probes[arm],
            changed_candidates=int(len(changes)),penalty_quantile_10_50_90=None if not len(changes) else
            np.quantile(changes,[.1,.5,.9]).tolist())
    return result,dict(candidates=len(current),common_coverage=int(use.sum()),by_displacement=evidence),use


def combine(current, current_geo, older, newer, threshold):
    first,older_info,old_use=make_scores(current,current_geo,older,threshold)
    last,newer_info,new_use=make_scores(current,current_geo,newer,threshold)
    coords={tuple(row):i for i,row in enumerate(current[:,1:])}
    assert len(coords)==len(current)
    out={"ordinary":current}
    counts={}
    for method in SHIFTS:
        values=[]
        for bank in (first,last):
            chosen=bank[method]
            positions=[coords[tuple(point)] for point in chosen[:,1:]]
            scores=np.empty(len(current))
            scores[positions]=chosen[:,0]
            values.append(scores)
        scores=np.where(new_use,values[1],values[0])
        order=np.argsort(-scores,kind="stable")
        out[method]=np.column_stack([scores[order],current[order,1:]])
        counts[method]=int(np.count_nonzero(scores!=current[:,0]))
    return out,dict(num_candidates=len(current),earlier=older_info,later=newer_info,
        use_later=int(new_use.sum()),use_earlier_only=int((old_use&~new_use).sum()),
        use_neither=int((~old_use&~new_use).sum()),both_measured=int((old_use&new_use).sum()),
        changed_candidates=counts)


def predict(data,day,background,threshold,newer=None):
    info={}
    cache=data/HERE.name
    prefix="" if newer is None else "both_"
    current_geo=grid(day)
    for scope in (("full",) if day==CAL else ("full","sub")):
        current=calls(data,day,scope)
        if newer is None:
            result,info[scope],_=make_scores(current,current_geo,background,threshold)
        else:
            result,info[scope]=combine(current,current_geo,background,newer,threshold)
        np.savez_compressed(cache/f"{prefix}{day}_{scope}.npz",**result)
    save(f"{prefix}support_{day}.json",info)


def bootstrap(data):
    background,record=archive(data)
    save("archive.json",record)
    old=get(PUBLIC/"dense_polar_channels/thresholds.json")["locks"]["aligned"]
    predict(data,CAL,background,old["cal_recall80"])
    _,refs,aff,inv=core.adapt.read_truth(CAL,data)
    selected=core.retained(refs,data/"dense_polar_channels"/CAL)
    admitted=[(k,p) for k,p,r,c in selected if core.split(CAL,r,c)=="cal" and core.adapt.inside(r,c)]
    ships=sum(k=="ship" for k,_ in admitted)
    assert ships==52 and abs(get(PUBLIC/"candidate_background_control"/f"scan_{CAL}.json")["area_km2"]-AREA_JULY)<1e-9
    station={}
    checks={}
    with np.load(data/HERE.name/f"{CAL}_full.npz",allow_pickle=False) as models:
        for arm in models.files:
            rows=core.mark(models[arm],admitted,aff,inv)
            lock,_,_=core.perf(rows,ships,AREA_JULY)
            lock["common_previous_high_recall"]=old["cal_recall80"]
            lock["common_previous_strict"]=old["cal_strict"]
            station[arm]=lock
            checks[arm]=core.summaries(rows,ships,AREA_JULY,lock)
    save("thresholds.json",dict(calibration_date=CAL,archive_date=ARCHIVE,ships=ships,area_km2=AREA_JULY,
                              archive_input_score_threshold=old["cal_recall80"],methods=station))
    save("calibration.json",checks)


def evaluate(data,secondary=False):
    file=HERE/"thresholds.json"
    lock=get(file)
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    assert lock["ships"]==52 and lock["archive_date"]==ARCHIVE
    background,record=archive(data)
    assert record==get(HERE/"archive.json")
    score_locks=lock["methods"]
    prefix=""
    newer=None
    if secondary:
        newer,extra=archive(data,CAL)
        save("second_archive.json",extra)
        prefix="both_"
        prior=get(PUBLIC/"dense_polar_channels/thresholds.json")["locks"]["aligned"]
        score_locks={k:dict(common_previous_high_recall=prior["cal_recall80"],
                             common_previous_strict=prior["cal_strict"],
                             common_previous_best_f1=prior["cal_best_f1"])
                     for k in score_locks}
    combined=defaultdict(lambda:defaultdict(list))
    exposure=defaultdict(float)
    denominator=Counter()
    collected={}
    for day in DATES:
        predict(data,day,background,lock["archive_input_score_threshold"],newer=newer)
        refs,aff,inv=core.reference_sets(day,data)
        by_scope={}
        for scope,(truth,area) in refs.items():
            area_key="sub" if scope.startswith("external") else "full"
            n=sum(k=="ship" for k,_ in truth)
            by_scope[scope]=dict(area_km2=area,roles=Counter(k for k,_ in truth),methods={})
            exposure[scope]+=area
            denominator[scope]+=n
            with np.load(data/HERE.name/f"{prefix}{day}_{area_key}.npz",allow_pickle=False) as models:
                for method,a in models.items():
                    rows=core.mark(a,truth,aff,inv)
                    combined[scope][method].extend(rows)
                    score=core.summaries(rows,n,area,score_locks[method])
                    by_scope[scope]["methods"][method]=score
                    if method=="ordinary" and scope in ("full_supported","full_nominal"):
                        old=get(PUBLIC/"dense_polar_channels"/f"scores_{day}.json")["models"]["aligned"]
                        base=old["searchable" if scope=="full_supported" else "original"]
                        assert score["ranking"]==base["ranking"]
                        assert score["locked"]["common_previous_high_recall"]==base["locked"]["cal_recall80"]
        collected[day]=by_scope
    joint={}
    for scope,arms in combined.items():
        area=exposure[scope];count=denominator[scope]
        joint[scope]=dict(ships=count,area_km2=area,methods={
            k:core.summaries(sorted(v,key=lambda row:-row[0]),count,area,score_locks[k]) for k,v in arms.items()})
    assert digest==hashlib.sha256(file.read_bytes()).hexdigest()
    save(prefix+"results.json",dict(pooled=joint,dates=collected,thresholds_sha256=digest,
             uses_only_existing_original_workpoints=secondary,formal_confirmation="unscored"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","evaluate","both"))
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    (args.data/HERE.name).mkdir(exist_ok=True,parents=True)
    if args.stage=="calibrate":
        bootstrap(args.data)
    else:
        evaluate(args.data,secondary=args.stage=="both")
