"""Preserve the original search area and assign each shifted-view call to one original chip."""
import argparse
from collections import Counter,defaultdict
import sys

import numpy as np
from pyproj import CRS,Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point,Polygon,LineString,shape
from shapely.ops import transform,unary_union
from shapely.prepared import prep
from types import SimpleNamespace

from pairs import DAYS,HERE,ROOT,WIDTH,gridmeta,owner,paths,read,save,valid_field
sys.path.insert(0,str(ROOT/"explicit_nonship_training"))
from audit_effect import agreement,matched
from score_ground import curve,geocode,mark_scene,reference_by_product


def box_centre(b):
    return (b[0]+b[2])/2,(b[1]+b[3])/2


def in_band(x,y,axis,side):
    across,along=(x,y) if axis=="col" else (y,x)
    return (0<=across<WIDTH if side=="b" else 512-WIDTH<=across<512) and WIDTH<=along<512-WIDTH


def map_calls(day):
    _,signal,out=paths(day)
    pairs=read(out/"pairs.json")
    _,geos=gridmeta(day)
    bands=defaultdict(list)
    fields={}
    normalization=[]
    for pair in pairs:
        view_hi=np.percentile(np.load(out/"views"/(pair["id"]+".npy")),99.8)
        for side in ("a","b"):
            k=pair[side]
            bands[k].append((pair["axis"],side))
            a=np.load(signal/"images"/(k+".npy"),mmap_mode="r")
            if k not in fields:
                fields[k]=valid_field(a,geos[k])
            hi=np.percentile(a,99.8)
            normalization.append(20*np.log10(max(view_hi,1.e-6)/max(hi,1.e-6)))
    def is_supported(k,x,y):
        return k in fields and 0<=x<512 and 0<=y<512 and fields[k][int(np.clip(np.rint(y),0,511)),int(np.clip(np.rint(x),0,511))]
    origin=ROOT/"rolling_origin/private"/(DAYS[day]+"_boxes.json")
    original=read(origin)
    seam=read(out/"seam_predictions.json")
    assert set(seam)=={p["id"] for p in pairs}
    added=defaultdict(list)
    nclipped=0
    nall=0
    for pair in pairs:
        row=seam[pair["id"]]
        for b,score in zip(row["boxes"],row["scores"]):
            nall+=1
            x,y=box_centre(b)
            own=owner(x,y,pair)
            if own is None:
                continue
            k,dx,dy=own
            x,y=x+dx,y+dy
            if not is_supported(k,x,y):
                continue
            assert sum(in_band(x,y,axis,side) for axis,side in bands[k])==1
            # Evaluation uses the original mapped centre; clip symmetrically when its box straddles a seam.
            w,h=(b[2]-b[0])/2,(b[3]-b[1])/2
            half_w,half_h=min(w,x,512-x),min(h,y,512-y)
            nclipped+=int(half_w<w or half_h<h)
            mapped=[x-half_w,y-half_h,x+half_w,y+half_h]
            assert np.allclose(box_centre(mapped),(x,y))
            added[k].append((mapped,score))
    remain,append={},{}
    removed=0
    for k,row in original.items():
        keep=[]
        for b,s in zip(row["boxes"],row["scores"]):
            x,y=box_centre(b)
            if is_supported(k,x,y) and any(in_band(x,y,axis,side) for axis,side in bands[k]):
                removed+=1
            else:
                keep.append((b,s))
        for result,source in ((remain,keep),(append,list(zip(row["boxes"],row["scores"])))):
            data=source+added[k]
            result[k]=dict(boxes=[b for b,s in data],scores=[s for b,s in data])
    p={"original":origin,"replace":out/"replace.json","append":out/"append.json"}
    save(p["replace"],remain)
    save(p["append"],append)
    info=dict(n_views=len(pairs),n_all_seam_candidates=nall,n_origin_removed=removed,n_new_added=sum(map(len,added.values())),
              n_new_boxes_symmetrically_clipped=nclipped,
              view_99p8_vs_original_ratio_db_min_median_max=np.percentile(normalization,[0,50,100]).tolist() if normalization else None)
    return p,pairs,geos,info


def choose(marks,n,area):
    pts=curve(marks,n,area)
    best=[p for p in pts if p["precision"] is not None and p["precision"]>=.9 and p["fp_per_1000_km2"]<=1]
    work={"best_budget":max(best,key=lambda p:(p["recall"],p["threshold"])) if best else None}
    for pct in (50,80):
        work["first"+str(pct)]=next((p for p in pts if p["recall"]>=pct/100),None)
    return {k:v["threshold"] if v else None for k,v in work.items()}


def seam_distances(water,pieces,pairs,geos,ships,baseline_covered):
    c=water.centroid
    crs=CRS.from_proj4(f"+proj=aeqd +lat_0={c.y} +lon_0={c.x} +datum=WGS84 +units=m")
    metric=Transformer.from_crs(4326,crs,always_xy=True).transform
    belts=[]
    lines=[]
    adjacent_gap=[]
    for pair in pairs:
        traces=[]
        valid_pair=False
        for side in ("a","b"):
            k=pair[side];g=geos[k]
            def coord(across,along):
                x,y=(across,along) if pair["axis"]=="col" else (along,across)
                lat,lon=g.geo(y,x)
                return float(lon),float(lat)
            start=512-WIDTH if side=="a" else 0
            poly=Polygon([coord(start,WIDTH),coord(start+WIDTH,WIDTH),coord(start+WIDTH,512-WIDTH),coord(start,512-WIDTH)])
            area=pieces[k].intersection(water).intersection(poly)
            edge=511.5 if side=="a" else -.5
            trace=[coord(edge,h) for h in (WIDTH,255.5,512-WIDTH)]
            traces.append(trace)
            if not area.is_empty:
                belts.append(transform(metric,area))
                valid_pair=True
        adjacent_gap.extend([Point(metric(*a)).distance(Point(metric(*b))) for a,b in zip(*traces)])
        if valid_pair:
            lines.extend(transform(metric,LineString(t)) for t in traces)
    if not belts:
        return dict(affected_ship_centres=0,ships_within_200m_of_band=0,previously_uncovered_within_201m_of_band=0,
                    seam_distance_counts={str(k):0 for k in (50,100,200,500)})
    union=unary_union(belts)
    edges=unary_union(lines)
    pts=[Point(metric(*p)) for p in ships]
    return dict(affected_ship_centres=sum(union.covers(p) for p in pts),
                ships_within_200m_of_band=sum(union.distance(p)<=200 for p in pts),
                previously_uncovered_within_201m_of_band=sum(union.distance(p)<=201 and not flag
                                                            for p,flag in zip(pts,baseline_covered)),
                seam_distance_counts={str(k):sum(edges.distance(p)<=k for p in pts) for k in (50,100,200,500)},
                seam_latlon_interface_gap_median_max_m=np.percentile(adjacent_gap,[50,100]).tolist())


def ll_from_xyz(p):
    return (np.rad2deg(np.arctan2(p[1],p[0])),np.rad2deg(np.arctan2(p[2],np.hypot(p[0],p[1]))))


def evaluate(day):
    evidence,signal,out=paths(day)
    lock=HERE/"july06_thresholds.json"
    thresholds=None if day=="20200706" else read(lock)["models"]
    preds,pairs,geos,info=map_calls(day)
    area_results={}
    pieces={str(f["properties"]["id"]):shape(f["geometry"]) for f in read(evidence/"searchable.geojson")["features"]}
    for coast in ("ne","gshhg"):
        f,=read(evidence/("water_"+coast+".geojson"))["features"]
        sea=shape(f["geometry"]); scene=f["properties"]["product"];area=f["properties"]["area_km2"]
        region={scene:prep(sea)}
        refs=reference_by_product(evidence/"source.csv",region)
        ships=[r[1] for r in refs[scene] if r[0]=="ship"]
        calls={}
        marks={}
        for m,path in preds.items():
            a=SimpleNamespace(predictions=path,validation=signal/"native",safe=ROOT/"engineering_local/safe_annotations",format="projected")
            calls[m]=geocode(a,region,{k:prep(v) for k,v in pieces.items()},expected_charts=len(pieces))
            marks[m]=mark_scene(refs[scene],calls[m][scene])[0]
        if thresholds is None:
            thresholds={m:choose(v,len(ships),area) for m,v in marks.items()}
            data=dict(day=day,coast=coast,models=thresholds)
            if lock.exists() and read(lock)!=data:
                raise ValueError("July 6 thresholds differ from existing lock")
            save(lock,data)
        results={}
        ids={}
        unbounded={}
        base_covered=None
        for m in preds:
            operating=dict(thresholds[m],common_strict=thresholds["original"]["best_budget"],common_half=thresholds["original"]["first50"])
            results[m],ids[m]={},{}
            for name,cut in operating.items():
                if cut is None:
                    results[m][name]=None
                else:
                    results[m][name],ids[m][name]=matched(refs,calls[m],cut,area)
            points=[c[1] for c in calls[m][scene]]
            t=cKDTree(np.asarray(points).reshape(-1,3))
            covered=[bool(t.query_ball_point(s,200)) for s in ships]
            if m=="original":
                base_covered=covered
            unbounded[m]=dict(ships_with_any_candidate_within_200m=sum(covered),
                              hits_after_full_list_association=sum(k=="tp" for _,k in marks[m]))
        changes={m:{k:agreement(ids["original"][k],v) for k,v in row.items() if k in ids["original"]} for m,row in ids.items() if m!="original"}
        area_results[coast]=dict(area_km2=area,ships=len(ships),models=results,identity_changes=changes,candidate_coverage=unbounded,
                                 sea_geometry=seam_distances(sea,pieces,pairs,geos,[ll_from_xyz(p) for p in ships],base_covered))
    save(HERE/(day+"_results.json"),dict(inference=info,coasts=area_results))
    print(day,info,thresholds,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",choices=DAYS)
    evaluate(p.parse_args().day)
