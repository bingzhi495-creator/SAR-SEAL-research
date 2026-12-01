"""Score an author's whole-GRD vessel map and registered RD-only detectors on the identical sea and events."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point,shape
from shapely.ops import transform
from shapely.prepared import prep

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TEACHER=ROOT/"denmark_sar_teacher"
sys.path.insert(0,str(TEACHER/"private/geodeps"))
from pyproj import Transformer
import rasterio.features
from affine import Affine
sys.path.insert(0,str(TEACHER))
from evaluate import detections
sys.path.insert(0,str(ROOT))
from score_ground import curve,geocode,mark_scene,metrics,reference_by_product,xyz

DAYS=("20200719","20200724")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def identity_and_score(truth,calls,area,cut):
    calls=sorted(calls,key=lambda c:-c[0])
    positions=np.array([r[1] for r in calls]).reshape(-1,3)
    values=np.array([r[1] for r in truth])
    nearest=cKDTree(values)
    tree=cKDTree(positions)
    cross=defaultdict(list)
    for pair in tree.query_pairs(75,output_type="ndarray"):
        i,j=sorted(map(int,pair))
        if calls[i][2]!=calls[j][2]:
            cross[i].append(j)
    omit,used=set(),set()
    distances=[]
    for i,(_,pt,_) in enumerate(calls):
        if i in omit:
            continue
        omit.update(cross[i])
        possible=sorted(nearest.query_ball_point(pt,200),key=lambda j:np.linalg.norm(values[j]-pt))
        match=next((j for j in possible if truth[j][0]=="ship" and j not in used),None)
        if match is not None:
            used.add(match)
            distances.append(float(np.linalg.norm(values[match]-pt)))
    labels,merged=mark_scene(truth,calls)
    counts=Counter(v for _,v in labels)
    assert len(used)==counts["tp"] and merged==len(omit)
    result=metrics(counts,sum(r=="ship" for r,_ in truth),area,cut)
    return used,result


def match_operating_points(truth,calls,area,teacher):
    marks,_=mark_scene(truth,calls)
    ships=sum(role=="ship" for role,_ in truth)
    zero=metrics(Counter(),ships,area,None)
    points=[zero]+curve(marks,ships,area)
    recall_match=next((p for p in points if p["tp"]>=teacher["tp"]),None)
    affordable=[p for p in points if p["fp"]<=teacher["fp"]]
    budget_match=max(affordable,key=lambda p:(p["tp"],-p["fp"]))
    return dict(post_hoc=True,entire_tied_score_groups=True,teacher_tp=teacher["tp"],teacher_fp=teacher["fp"],
        first_reaches_teacher_recall=recall_match,highest_recall_within_teacher_fp=budget_match,all_candidates=points[-1])


def coverage(vv,vh,grid,epsg,sea,truth,physical=False):
    def supported(a,b):
        return a&b if physical else (a!=-32768)&(b!=-32768)
    t=Transformer.from_crs(4326,epsg,always_xy=True)
    area=transform(t.transform,sea)
    inv=~grid
    xa,ya,xb,yb=area.bounds
    x0,y0=inv*(xa,yb)
    x1,y1=inv*(xb,ya)
    height,width=vv.shape
    lo_x,hi_x=max(0,int(np.floor(x0))),min(width,int(np.ceil(x1)))
    lo_y,hi_y=max(0,int(np.floor(y0))),min(height,int(np.ceil(y1)))
    sampled=valid=0
    for y in range(lo_y,hi_y,256):
        end=min(y+256,hi_y)
        region=rasterio.features.geometry_mask([area],(end-y,hi_x-lo_x),grid*Affine.translation(lo_x,y),invert=True)
        good=supported(vv[y:end,lo_x:hi_x],vh[y:end,lo_x:hi_x])
        sampled+=int(region.sum())
        valid+=int((region&good).sum())
    r=np.stack([pt for _,pt in truth])
    lon=np.degrees(np.arctan2(r[:,1],r[:,0]))
    lat=np.degrees(np.arctan2(r[:,2],np.hypot(r[:,0],r[:,1])))
    x,y=t.transform(lon,lat)
    px,py=inv*(x,y)
    xx,yy=np.floor(px).astype(int),np.floor(py).astype(int)
    ok=(xx>=0)&(xx<width)&(yy>=0)&(yy<height)
    ok[ok]=supported(vv[yy[ok],xx[ok]],vh[yy[ok],xx[ok]])
    return dict(water_grid_centres_inside_image_extent=sampled,valid_both_polarizations_water_grid_centres=valid,
        valid_water_grid_km2=valid*abs(grid.a*grid.e-grid.b*grid.d)/1e6,
        reference_roles_with_valid_both_channels=dict(Counter(truth[i][0] for i in np.flatnonzero(ok))))


def components(work):
    image=read(work/"image.json")
    grid=Affine(*image["affine"])
    vv,vh=[np.load(work/(n+"_dB.npy"),mmap_mode="r") for n in ("VV","VH")]
    shape_rc=tuple(image["shape"])
    if vv.shape!=shape_rc or vh.shape!=shape_rc or grid.b or grid.d or grid.a!=10 or grid.e!=-10:
        raise ValueError("Incompatible UTM input")
    c,v=[np.load(work/(n+".npy"),mmap_mode="r") for n in ("center","vessel")]
    if c.shape!=shape_rc or v.shape!=shape_rc:
        raise ValueError("Component map size differs from inputs")
    result_file=work/"source_components.npz"
    if not result_file.is_file():
        ys,xs,scores,flag=detections(c,v,work)
        np.savez(result_file,y=ys,x=xs,score=scores,classified=flag)
    with np.load(result_file,allow_pickle=False) as arr:
        ys,xs,scores,flag=(arr[k] for k in ("y","x","score","classified"))
    ee,nn=grid*(xs+.5,ys+.5)
    lon,lat=Transformer.from_crs(image["epsg"],4326,always_xy=True).transform(ee,nn)
    valid=(vv[ys,xs]!=-32768)&(vh[ys,xs]!=-32768)
    return lon,lat,scores,flag,valid,grid,image["epsg"],vv,vh


def run(day,variant):
    inventory=read(HERE/"audit.json")["dates"][day]
    work=HERE/"private"/day
    if variant=="official":
        work=work/"official"
    if inventory["competition_fold"]!=77 or inventory["used_in_single_model_fit"]:
        raise ValueError("Outside the author's five internal hold-outs")
    evidence=(ROOT/"third_development_footprint/additional"/day/"private" if day==DAYS[0]
              else ROOT/"later_acquisitions"/day/"private")
    signal=(ROOT/"third_development_signal/additional"/day/"private" if day==DAYS[0] else evidence)
    feature,=read(evidence/"water_ne.geojson")["features"]
    scene=feature["properties"]["product"]
    area=feature["properties"]["area_km2"]
    seawater=shape(feature["geometry"])
    regions={scene:prep(seawater)}
    region=regions[scene]
    truth=reference_by_product(evidence/"source.csv",regions)[scene]
    roles=Counter(r for r,_ in truth)
    pieces={str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(evidence/"searchable.geojson")["features"]}
    dates=read(ROOT/"later_acquisitions/admission.json")
    if day==DAYS[0]:
        assert (roles["ship"],len(pieces))==(146,364)
    else:
        assert (roles["ship"],len(pieces))==(154,379)
    lon,lat,scores,flag,valid,grid,epsg,vv,vh=components(work)
    inside=np.array([region.covers(Point(x,y)) for x,y in zip(lon,lat)])
    report=dict(date=day,searchable_area_km2=area,reference_counts=dict(roles),registered_charts=len(pieces),
        full_image_components=len(flag),full_image_classified_vessel=int(flag.sum()),
        within_sea_components=int(inside.sum()),within_sea_classified_vessel=int((inside&flag).sum()),
        within_sea_vessel_on_valid_both=int((inside&flag&valid).sum()),teacher={},rd_only={})
    report["dual_polarization_coverage"]=coverage(vv,vh,grid,epsg,seawater,truth)
    if variant=="official":
        support=[np.load(work/(pol+"_physical.npy"),mmap_mode="r") for pol in ("VV","VH")]
        if not all(m.shape==vv.shape and m.dtype==bool for m in support):
            raise ValueError("Positive-linear-echo support mask and model array differ")
        report["physical_positive_echo_coverage"]=coverage(*support,grid,epsg,seawater,truth,physical=True)
    teacher_sets={}
    for name,keep in (("all_objects",inside),("classified_vessel",inside&flag)):
        calls=[(float(scores[i]),xyz(lat[i],lon[i]),"whole_map") for i in np.flatnonzero(keep)]
        teacher_sets[name],report["teacher"][name]=identity_and_score(truth,calls,area,None)
    teacher=teacher_sets["classified_vessel"]
    history=read(ROOT/"historical_revisit"/(day+".json"))["ne"]["models"]["baseline"]["frozen_common"]
    bridge=read(ROOT/"unsupervised_heatmap_bridge"/("score_"+day+".json"))["models"]
    configs={
        "previous_box":(ROOT/("rolling_proposals/expanded/"+day+"/private/zero100.json") if day==DAYS[0] else evidence/"base_zero100.json",
                        dates["locked_scores"],{k:v["score"] for k,v in history.items()}),
        "aligned_heatmap_no_rd_labels":(ROOT/"unsupervised_heatmap_bridge/private"/day/"aligned.json",
                        read(ROOT/"unsupervised_heatmap_bridge/rd_thresholds.json")["aligned"],bridge["aligned"]["rd_thresholds"]),
        "rd_supervised_heatmap":(ROOT/"heatmap_transfer/private"/day/"rd_to_rd.json",
                        read(ROOT/"heatmap_transfer/thresholds.json")["rd_to_rd"],bridge["rd_supervised"]["rd_thresholds"])}
    for name,(file,cuts,prior) in configs.items():
        args=SimpleNamespace(validation=signal/"native",safe=ROOT/"engineering_local/safe_annotations",predictions=file,format="projected")
        points=geocode(args,regions,pieces,len(pieces)).get(scene,[])
        result={}
        for tier in ("first80","best_budget"):
            cut=cuts[tier]
            keep=[c for c in points if c[0]>=cut]
            ids,scored=identity_and_score(truth,keep,area,cut)
            known=prior[tier]
            if any(scored[k]!=known[k] for k in ("tp","fp","fn","threshold","breakdown")):
                raise ValueError("Previously frozen RD scores did not reproduce")
            result[tier]=dict(score=scored,overlap_with_classified_teacher=dict(both=len(ids&teacher),
                teacher_only=len(teacher-ids),rd_only=len(ids-teacher),neither=roles["ship"]-len(teacher|ids)))
        result["post_hoc_same_recall_or_fp"]=match_operating_points(truth,points,area,report["teacher"]["classified_vessel"])
        report["rd_only"][name]=result
    report["variant"]=variant
    prefix="score_official_" if variant=="official" else "score_"
    save(HERE/(prefix+day+".json"),report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("day",choices=DAYS)
    parser.add_argument("--variant",choices=("official","legacy"),default="legacy")
    args=parser.parse_args()
    run(args.day,args.variant)
