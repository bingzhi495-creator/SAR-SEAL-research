"""Test same-acquisition author OWI fields with fixed ordinary West RD candidates."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import shapely
import zstandard
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "west_balanced_pair_rank"), str(PUBLIC)]
import run_pair as engine
from extract_current import read_calls

EARLY, LATE = engine.EARLY, engine.LATE
ARMS = ("original","catalogue","null_weather","real_weather","distant_weather",
        "catalogue_null_weather","catalogue_real_weather","catalogue_distant_weather")
LOCAL = (0,1,2,4,7,9)
WIDTHS = (0.,.25,.5,1.)
MIN_DONOR_DISTANCE = 5000.


def float_list(xml, tag):
    return np.fromstring(xml.findtext(tag, ""),sep=" ")


def archive_weather(path):
    scenes=engine.audit.read(PUBLIC/"west_grd_novelty/sources.json")
    converters={d:Transformer.from_crs(4326,32600+int(scenes[d]["zone"]),always_xy=True)
                for d in (*EARLY,*LATE)}
    grouped={d:[] for d in (*EARLY,*LATE)}
    counts={d:Counter() for d in grouped}
    with engine.audit.ordinary(path).open("rb") as compressed, zstandard.ZstdDecompressor().stream_reader(compressed) as raw:
        with tarfile.open(fileobj=raw,mode="r|") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".xml"):
                    continue
                xml=ET.fromstring(archive.extractfile(member).read())
                product=xml.findtext(".//SARProduct","").split("_")
                if len(product)<9 or product[5][:8] not in grouped:
                    continue
                day=product[5][:8]
                item=counts[day]
                item["xml"]+=1
                wind=xml.find(".//WindData")
                coords=xml.find(".//Corner_Coord")
                speed=float(wind.findtext("Speed","nan") or "nan") if wind is not None else np.nan
                direction=float(wind.findtext("Direction","nan") or "nan") if wind is not None else np.nan
                if not (0. <= speed <= 50 and 0 <= direction <= 360) or coords is None:
                    continue
                lat,lon,sample,line=(float_list(coords,k) for k in ("Latitude","Longitude","SARData_Sample","SARData_Line"))
                if any(a.shape!=(4,) or not np.isfinite(a).all() for a in (lat,lon,sample,line)):
                    continue
                east,north=converters[day].transform(lon,lat)
                xy=np.column_stack((east,north))
                transform=np.column_stack((np.ones(4),sample-sample.mean(),line-line.mean()))
                if np.linalg.matrix_rank(transform)!=3:
                    continue
                axis=np.linalg.lstsq(transform,xy-xy.mean(0),rcond=None)[0][1]
                hull=shapely.MultiPoint(xy).convex_hull
                if hull.area<=0 or np.linalg.norm(axis)==0:
                    continue
                item["usable_weather_geometry"]+=1
                grouped[day].append((xml.findtext(".//SLCSwath",""),hull,xy.mean(0),speed,direction,
                                     float(np.arctan2(axis[0],axis[1]))))
    return grouped,counts


def donor_map(rows):
    centers=np.asarray([r[2] for r in rows])
    swath=np.array([r[0] for r in rows])
    donor=np.full(len(rows),-1,dtype=int)
    for band in np.unique(swath):
        select=np.flatnonzero(swath==band)
        distance=cdist(centers[select],centers[select])
        legal=distance>=MIN_DONOR_DISTANCE
        # Minimize distance among maximum-size wind permutations to limit gross geography changes.
        cost=np.where(legal,distance,1.e12)
        dest,src=linear_sum_assignment(cost)
        ok=legal[dest,src]
        donor[select[dest[ok]]]=select[src[ok]]
    return donor


def map_weather(rows, xy):
    centers=np.asarray([r[2] for r in rows])
    values=np.array([[r[3],r[4],r[5]] for r in rows])
    polygons=np.array([r[1] for r in rows],dtype=object)
    tree=shapely.STRtree(polygons)
    dest,src=tree.query(shapely.points(xy),predicate="covered_by")
    dist=np.square(xy[dest]-centers[src]).sum(1)
    ranked=np.lexsort((src,dist,dest))
    keep=np.r_[True,np.diff(dest[ranked])!=0] if len(ranked) else np.zeros(0,bool)
    touched=ranked[keep]
    mapped=np.full(len(xy),-1,dtype=int)
    mapped[dest[touched]]=src[touched]
    donor=donor_map(rows)
    real=np.full((len(xy),2),np.nan)
    sham=real.copy()
    actual=mapped>=0
    safe=actual.copy()
    safe[actual] &= donor[mapped[actual]]>=0
    for arm,ok,lookup in ((real,actual,np.arange(len(rows))),(sham,safe,donor)):
        ix=mapped[ok]
        speed,angle,_=values[lookup[ix]].T
        along=speed*np.cos(2*(np.deg2rad(angle)-values[ix,2]))
        arm[ok]=np.column_stack((speed,along))
    near_distance=np.linalg.norm(xy[actual]-centers[mapped[actual]],axis=1)
    placebo_distance=np.linalg.norm(centers[mapped[safe]]-centers[donor[mapped[safe]]],axis=1)
    return real,sham,dict(inside_valid_weather=int(actual.sum()),inside_and_with_donor=int(safe.sum()),
                          covered_patches=len(np.unique(mapped[actual])),
                          median_patch_center_distance_m=float(np.median(near_distance)) if len(near_distance) else None,
                          median_control_distance_m=float(np.median(placebo_distance)) if len(placebo_distance) else None)


def frame(project,data,day,scope,rows):
    bank=engine.audit.ordinary(data/"rd_local_scale_rank"/f"{day}_features.npz")
    with np.load(bank,allow_pickle=False) as archive:
        calls,local,valid=(archive[f"{scope}_{k}"] for k in ("calls","features","valid"))
    if scope!="train":
        np.testing.assert_array_equal(calls,engine.original(data,day,scope))
    if scope=="train":
        _,_,origin=read_calls(data,project,day,"full")
        source=engine.audit.ordinary(data/"rd_masked_patch_rank"/f"{day}_patches.npz")
        with np.load(source,allow_pickle=False) as archive:
            np.testing.assert_array_equal(calls,archive["train_calls"])
    else:
        checked,_,origin=read_calls(data,project,day,scope)
        np.testing.assert_array_equal(calls,checked)
    xy=engine.audit.points(calls,origin)
    weather,placebo,counts=map_weather(rows,xy)
    common=valid & np.isfinite(weather).all(axis=1)&np.isfinite(placebo).all(axis=1)
    fixed=calls[:,0]>=engine.RD_CUT
    counts.update(candidates=len(calls), common=int(common.sum()), baseline_alarm=int(fixed.sum()),
                  common_at_baseline=int((common&fixed).sum()), inside_weather_at_baseline=int((fixed & np.isfinite(weather).all(1)).sum()))
    x=np.column_stack((calls[:,0],local[:,LOCAL]))
    groups={}
    for k,v in (("null_weather",np.zeros_like(weather)),("real_weather",weather),("distant_weather",placebo)):
        groups[k]=np.column_stack((x,v,v*(local[:,2]-local[:,4])[:,None]))
    return calls,common,groups,counts


def fit(project,data,rows):
    X={k:[] for k in ("null_weather","real_weather","distant_weather")}
    y=[]; w=[]; aggregates={}
    for day in EARLY:
        calls,support,fields,notes=frame(project,data,day,"train",rows[day])
        ids,roles,_=engine.labelled(data,project,day,calls)
        ok=support[ids] & (roles>0)
        labels=(roles[ok]==2)
        by_class=np.bincount(labels.astype(int),minlength=2)
        aggregates[day]={**notes,"training_nonship":int(by_class[0]),"training_ship":int(by_class[1])}
        if min(by_class)==0:
            raise RuntimeError(f"Both known roles must be present on {day}")
        for k,parts in X.items():
            parts.append(fields[k][ids[ok]])
        y.append(labels)
        w.append(1./by_class[labels.astype(int)])
    full_y=np.concatenate(y)
    weight=np.concatenate(w)
    weight*=len(weight)/weight.sum()
    models={}
    for k,parts in X.items():
        matrix=np.concatenate(parts)
        mean=matrix.mean(0)
        scale=matrix.std(0).clip(min=.1)
        estimator=LogisticRegression(C=.20,max_iter=300,solver="lbfgs",tol=1.e-9)
        estimator.fit((matrix-mean)/scale,full_y,sample_weight=weight)
        models[k]=(mean,scale,estimator)
        aggregates[k]={"fit_iterations":int(estimator.n_iter_[0]),
                       "n_coefficients":int(estimator.coef_.size+1),
                       "coefficient_signature":sha256(estimator.coef_.astype("<f8").tobytes()+estimator.intercept_.astype("<f8").tobytes()).hexdigest()}
        if estimator.n_iter_[0]>=estimator.max_iter:
            raise RuntimeError("Small logistic fit did not converge")
    return models,aggregates


def score_frame(project,data,day,scope,rows,models):
    calls,valid,features,summary=frame(project,data,day,scope,rows)
    if day in EARLY:
        truth,grid=engine.references(project,data,day)
        graph,_=engine.scene(calls,engine.sphere(calls,grid),truth)
    else:
        origin=engine.audit.origin(data,day,engine.original(data,day,"full"))
        graph=engine.scene_for(calls,engine.audit.references(project,data,day,origin)[scope],origin)
    penalty={}
    for k,(mean,scale,model) in models.items():
        array=np.zeros(len(calls))
        array[valid]=model.predict_proba((features[k][valid]-mean)/scale)[:,0]
        penalty[k]=array
    return calls,graph,engine.two_dates(project,graph.positions),penalty,summary,valid


def emit(row,arm,width):
    calls,graph,history,penalty,*_=row
    output=calls.copy()
    key=arm.removeprefix("catalogue_")
    if width>0:
        output[:,0]-=width*penalty[key]
    if arm.startswith("catalogue"):
        output=output[~history]
    return graph.mark(output)


def snapshot(fitted,arm,width,cut,n,area):
    marks=engine.rank_inputs({d:emit(frame,arm,width) for d,frame in fitted.items()})
    return engine.earlier_score.snapshot(marks,cut,n,area)


def calibrate(project,data,rows,models,training,file):
    n,area=engine.EXPECTED_TRAIN_AND_LOCK
    scopes={d:score_frame(project,data,d,"full",rows[d],models) for d in EARLY}
    assert sum(len(f[1].ship_ids) for f in scopes.values())==n
    base=engine.audit.read(PUBLIC/"west_grd_tile_recovery/lock.json")["locked"]
    phases={}
    for arm in ARMS:
        eligible=WIDTHS if arm not in ("original","catalogue") else (0.,)
        trials=[{"width":w,"at_original_high":snapshot(scopes,arm,w,engine.RD_CUT,n,area)}
                for w in eligible]
        choices=[p for p in trials if p["at_original_high"]["tp"] >= (4*n+4)//5]
        if arm in ("original","catalogue"):
            assert trials[0]["at_original_high"]==base[arm]["cal_recall80"]["point"]
        result=min(choices,key=lambda r:(r["at_original_high"]["fp"],-r["at_original_high"]["tp"],r["width"])) if choices else None
        phases[arm]={"trials":trials,"selected":result}
    engine.save(file,dict(training=training,calibrated=phases,ships=n,area_km2=area,
                          calibration_coverage={d:v[4] for d,v in scopes.items()},
                          late_reference_read_before_lock=False,formal_confirmation_scored=False))


def evaluate(project,data,rows,models,training,lock,file):
    info=engine.audit.read(lock)
    assert info["training"]==training and not info["formal_confirmation_scored"]
    original_lock=engine.audit.read(PUBLIC/"west_grd_tile_recovery/lock.json")["locked"]["original"]
    strict_cut=original_lock["cal_strict"]["point"]["threshold"]
    out={}
    for scope,(area,n) in engine.SCOPES.items():
        stages={d:score_frame(project,data,d,scope,rows[d],models) for d in LATE}
        assert sum(len(f[1].ship_ids) for f in stages.values())==n
        results={}
        by_role={}
        for name,setup in info["calibrated"].items():
            if setup["selected"] is None:
                continue
            w=setup["selected"]["width"]
            marks={d:emit(x,name,w) for d,x in stages.items()}
            ranks=engine.rank_inputs(marks)
            if name in ("original","catalogue"):
                by_role[name]={d:{k:{ "total":int(total),
                      "may_adjust":sum(flag for s,role,_,i in marks[d] if s>=engine.RD_CUT and role==k for flag in (bool(z[5][i]),))}
                      for k,total in Counter(v[1] for v in marks[d] if v[0]>=engine.RD_CUT).items()}
                      for d,z in stages.items()}
            results[name]={"width":w,
                           "locked_high":engine.earlier_score.snapshot(ranks,engine.RD_CUT,n,area),
                           "strict_original_threshold_same_width":engine.earlier_score.snapshot(
                               ranks,strict_cut,n,area),
                           "at_same_amplitude_one":snapshot(stages,name,0. if name in ("original","catalogue") else 1.,engine.RD_CUT,n,area),
                           "retrospective":engine.points(ranks,n,area,engine.RETRO)}
        for name,ship,extras in (("original",136,631),("catalogue",135,479)):
            if scope=="full":
                assert (results[name]["locked_high"]["tp"],results[name]["locked_high"]["fp"])==(ship,extras)
        out[scope]={"methods":results,"coverage":{d:v[4] for d,v in stages.items()},
                    "original_alarm_roles":by_role,"ship_references":n,"area":area,"budget":int(area//1000)}
    engine.save(file,dict(scopes=out,lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                          formal_confirmation_scored=False))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("probe","calibrate","replay"))
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--lock",type=Path,default=HERE/"lock.json")
    args=cli.parse_args()
    rows,counts=archive_weather(args.project/"engineering_local/train_labels.tar.zst")
    if args.phase=="probe":
        info={d: {scope:frame(args.project,args.data,d,scope,rows[d])[3] for scope in
                  (("train","full") if d in EARLY else ("full","sub"))} for d in (*EARLY,*LATE)}
        engine.save(args.output or HERE/"coverage.json",dict(metadata_counts=counts,coverage=info))
    else:
        models,train=fit(args.project,args.data,rows)
        if args.phase=="calibrate":
            calibrate(args.project,args.data,rows,models,train,args.output or args.lock)
        else:
            evaluate(args.project,args.data,rows,models,train,args.lock,args.output or HERE/"results.json")


if __name__=="__main__":
    main()
