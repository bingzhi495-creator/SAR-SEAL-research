"""Measure historical local contrast without current intensities and score a fixed hard background filter."""
import argparse
from collections import Counter
import sys
from types import SimpleNamespace
import warnings
from importlib.util import module_from_spec,spec_from_file_location

import numpy as np
import shapely
from sklearn.metrics import roc_auc_score
from shapely.geometry import shape
from shapely.ops import transform
from shapely.prepared import prep

from source import DAYS,LOCAL,OUT,ROOT,footprint,read,save
from raster import historical,mosaic,Transformer
sys.path.insert(0,str(ROOT))
from score_ground import curve,geocode,mark_scene,metrics,reference_by_product


def signature(histories,east,north):
    y,x=np.mgrid[-10:11,-10:11]
    disk=(x*x+y*y)<=100
    inner=np.stack([x[disk]*20.,y[disk]*20.],axis=1)
    angles=np.arange(24)*np.pi/12
    rings=np.concatenate([np.stack([r*np.cos(angles),r*np.sin(angles)],axis=1) for r in (250,300,350,400)])
    offs=np.concatenate((inner,rings))
    nin=len(inner)
    output=np.full(len(east),np.nan)
    if not len(east):return output
    order=np.lexsort((east,np.floor(north/5000)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        for start in range(0,len(order),160):
            ids=order[start:start+160]
            contrasts=[]
            supports=[]
            for hist in histories:
                v=mosaic(hist,east[ids],north[ids],offs,max_count=nin)
                a,b=v[:,:nin],v[:,nin:]
                supports.append((np.isfinite(a).mean(1)>=.9)&(np.isfinite(b).mean(1)>=.9))
                contrasts.append(a-np.nanmedian(b,axis=1)[:,None])
            common=np.minimum(*contrasts)
            ok=supports[0]&supports[1]&(np.isfinite(common).mean(1)>=.9)
            output[ids[ok]]=np.nanmax(common[ok],axis=1)
    return output


def ground_data(day):
    fp=footprint(day)
    water,=read(fp/"water_ne.geojson")["features"]
    scene=water["properties"]["product"]
    area=water["properties"]["area_km2"]
    water=shape(water["geometry"])
    region={scene:prep(water)}
    pieces={str(z["properties"]["id"]):prep(shape(z["geometry"])) for z in read(fp/"searchable.geojson")["features"]}
    sig=(ROOT/"third_development_signal/additional"/day/"private") if day==DAYS[0] else fp
    preds=(ROOT/"rolling_proposals/expanded"/day/"private/zero100.json") if day==DAYS[0] else fp/"base_zero100.json"
    args=SimpleNamespace(validation=sig/"native",safe=ROOT/"engineering_local/safe_annotations",predictions=preds,format="projected")
    calls=geocode(args,region,pieces,len(pieces)).get(scene,[])
    return water,area,calls,region,scene,len(pieces)


def coordinates(points,projection):
    xyz=np.stack(points)
    lon=np.degrees(np.arctan2(xyz[:,1],xyz[:,0]))
    lat=np.degrees(np.arctan2(xyz[:,2],np.hypot(xyz[:,0],xyz[:,1])))
    return projection.transform(lon,lat)


def operating(marks,n,area):
    series=curve(marks,n,area)
    high=next((p for p in series if p["recall"]>=.8),None)
    qual=[p for p in series if p["precision"] is not None and p["precision"]>=.90 and p["fp_per_1000_km2"]<=1]
    strict=max(qual,key=lambda p:(p["recall"],p["threshold"])) if qual else None
    ap=0.
    prev=0
    for p in series:
        if p["tp"]>prev:ap+=(p["tp"]-prev)*p["precision"]/n
        prev=p["tp"]
    return dict(posthoc_first_80=high,posthoc_strict=strict,AP=ap,all_candidates=series[-1])


def at(marks,n,area,cut):
    if cut is None:return None
    return metrics(Counter(kind for v,kind in marks if v>=cut),n,area,cut)


def rates(vals,roles,cut):
    out={}
    for role in sorted(set(roles)):
        pick=vals[roles==role]
        valid=np.isfinite(pick)
        count=int((pick>=cut).sum())
        out[role]=dict(total=len(pick),supported=int(valid.sum()),historically_bright=count,
                       fraction_among_supported=count/int(valid.sum()) if valid.any() else None)
    return out


def calculate(day,blind=False):
    ctl=read(OUT/("geocheck_"+day+".json"))
    if not all(g["median_within_patch_rank_correlation"]>g["median_180degree_rank_correlation"] for g in ctl.values()):
        raise ValueError("Land control failed; cannot interpret historical suppression")
    fit=day==DAYS[0]
    locked=OUT/"locked_exact.json"
    prior={} if fit or blind else read(locked)
    hist,epsg=historical(day)
    water,area,calls,region,scene,charts=ground_data(day)
    proj=Transformer.from_crs(4326,epsg,always_xy=True)
    sea=transform(proj.transform,water)
    xmin,ymin,xmax,ymax=sea.bounds
    x=np.arange(np.ceil(xmin/1000),np.ceil(xmax/1000))*1000
    y=np.arange(np.ceil(ymin/1000),np.ceil(ymax/1000))*1000
    xx,yy=np.meshgrid(x,y)
    ok=shapely.contains_xy(sea,xx,yy)
    cx,cy=coordinates([pt for _,pt,_ in calls],proj)
    east=np.concatenate([cx,xx[ok]])
    north=np.concatenate([cy,yy[ok]])
    blind_cache=LOCAL/("blind_candidates_exact_"+day+".npz")
    if blind:
        score=signature(hist,east,north)
        np.savez(blind_cache,east=east,north=north,contrast=score)
        return
    truth=reference_by_product(footprint(day)/"source.csv",region)[scene]
    roles=np.array([k for k,_ in truth])
    n=int((roles=="ship").sum())
    rx,ry=coordinates([pt for _,pt in truth],proj)
    if blind_cache.exists():
        with np.load(blind_cache,allow_pickle=False) as inputs:
            assert np.array_equal(east,inputs["east"]) and np.array_equal(north,inputs["north"])
            premeasured=inputs["contrast"]
    else:premeasured=None
    east=np.r_[rx,east]
    north=np.r_[ry,north]
    cache=LOCAL/("measured_exact_"+day+".npz")
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            assert np.array_equal(z["east"],east) and np.array_equal(z["north"],north)
            score=z["contrast"]
    else:
        score=signature(hist,east,north) if premeasured is None else np.r_[signature(hist,rx,ry),premeasured]
        np.savez(cache,east=east,north=north,contrast=score)
    ref,scan,lattice=np.split(score,[len(rx),len(rx)+len(cx)])
    if fit:
        trials={c:rates(ref,roles,c) for c in (8.,12.,16.)}
        selected=max(trials,key=lambda c:(trials[c]["nonship"]["fraction_among_supported"]-trials[c]["ship"]["fraction_among_supported"],c))
        prior=dict(calibration_date=day,threshold_dB=selected,reference_calibration=trials)
    cut=prior["threshold_dB"]
    flagged=scan>=cut
    refs=rates(ref,roles,cut)
    methods={"box":calls,"historical_suppression":[v for v,dropped in zip(calls,flagged) if not dropped]}
    report=dict(date=day,registered_charts=charts,area_km2=area,recurrence_threshold_dB=cut,reference=refs,
                original_sea_calls=len(calls),valid_history_calls=int(np.isfinite(scan).sum()),flagged_candidates=int(flagged.sum()),
                ground_lattice_1000m_cells=len(lattice),ground_lattice_supported=int(np.isfinite(lattice).sum()),
                estimate_fraction_supported_within_sea=float(np.isfinite(lattice).mean()),models={})
    known=np.isin(roles,("nonship","ship"))&np.isfinite(ref)
    report["reference_nonship_vs_ship_rank_AUC"]=float(roc_auc_score(roles[known]=="nonship",ref[known]))
    report["recurrence_dB_quantiles"]=dict((role,dict(zip(("p10","median","p90"),
        map(float,np.quantile(ref[(roles==role)&np.isfinite(ref)],(.1,.5,.9)))))) for role in sorted(set(roles)))
    scores={}
    for name,points in methods.items():
        marks,merged=mark_scene(truth,points)
        scores[name]=marks
        perf=operating(marks,n,area)
        perf["cross_chart_merged_before_association"]=merged
        report["models"][name]=perf
    if not fit:
        earlier=read(ROOT/"teacher_rd_transfer/score_20200724.json")["models"]["original_box"]
        if abs(report["models"]["box"]["AP"]-earlier["geographic_event_average_precision"])>1e-12:
            raise ValueError("Original cross-acquisition detector AP did not reproduce")
        assert report["models"]["box"]["posthoc_first_80"]==earlier["first_reaches_80pct_recall_posthoc"]
        report["original_box_AP_and_80pct_reproduced"]=True
    if fit:
        source_cuts={}
        for name,r in report["models"].items():
            for tier,key in (("80","posthoc_first_80"),("strict","posthoc_strict")):
                source_cuts[name+"_"+tier]=None if r[key] is None else r[key]["threshold"]
        prior["fixed_rd_cuts"]=source_cuts
        if locked.exists() and read(locked)!=json_roundtrip(prior):
            raise ValueError("Historical calibration settings changed")
        save(locked,prior)
    for name,marks in scores.items():
        report["models"][name]["locked_working_points"]={k:at(marks,n,area,v) for k,v in prior["fixed_rd_cuts"].items()}
    spec=spec_from_file_location("archived_ground_pairing",ROOT/"teacher_cohort_overlap/score.py")
    upstream=module_from_spec(spec)
    spec.loader.exec_module(upstream)
    report["same_threshold_matched_ship_id_aggregate"]={}
    for tier,cutoff in prior["fixed_rd_cuts"].items():
        if cutoff is None:continue
        retained={}
        for name,points in methods.items():
            support=[p for p in points if p[0]>=cutoff]
            ids,counters=upstream.identity_and_score(truth,support,area,cutoff)
            assert counters["breakdown"]==report["models"][name]["locked_working_points"][tier]["breakdown"]
            retained[name]=ids
        before,after=retained["box"],retained["historical_suppression"]
        report["same_threshold_matched_ship_id_aggregate"][tier]=dict(originally_found=len(before),still_found=len(before&after),
                                         lost_matching_after_filter=len(before-after),new_matching_after_filter=len(after-before))
    save(OUT/("result_exact_"+day+".json"),report)


def json_roundtrip(value):
    import json
    return json.loads(json.dumps(value))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day",choices=DAYS)
    p.add_argument("--blind-candidates",action="store_true")
    args=p.parse_args()
    calculate(args.day,args.blind_candidates)
