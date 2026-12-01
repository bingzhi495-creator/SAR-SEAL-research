"""Audit high-score attribution and test measured VH support in adjacent published charts."""
import argparse
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon,box
from shapely.strtree import STRtree

from windows import CAL,TEST,DATA,HERE,ROOT,READ,WRITE,Grid,adapt,curve,get_truth,map_scope,mark_scene,power,sources,summarize
from mosaic import inverse_bilinear
from rerank import training_rows,old_window_check


def support_audit(day,q,partial=False):
    cover,signal,_=sources(day)
    keys=sorted(READ(cover/"selection.json")["chart_ids"],key=int)
    grids=[Grid(signal/"native"/f"DB_OPENSAR_VD_{k}.xml") for k in keys]
    tree=STRtree([Polygon(np.column_stack((g.lon,g.lat))) for g in grids])
    inv=[SimpleNamespace(latitudes=g.lat,longitudes=g.lon) for g in grids]

    @lru_cache(maxsize=24)
    def chart(i):
        raw=power(signal/"images"/(keys[i]+".npy"))
        return raw,(raw>0).astype("float32")

    def merge(x,y,candidates):
        result=np.zeros(x.shape,dtype=np.float32)
        best=np.full(x.shape,-1,dtype=np.float32)
        for index in candidates:
            i=int(index)
            row,col=inverse_bilinear(inv[i],y,x)
            maps=(col.astype("float32"),row.astype("float32"))
            raw,mask=chart(i)
            inside=(row>=0)&(row<=511)&(col>=0)&(col<=511)
            nonzero=inside&(cv2.remap(mask,*maps,cv2.INTER_LINEAR)>=1)
            # Keep the measurement with the largest native-chip margin, and use key order for ties.
            margin=np.minimum.reduce([row,511-row,col,511-col]).astype("float32")
            take=nonzero&(margin>best)
            if take.any():
                result[take]=cv2.remap(raw,*maps,cv2.INTER_LINEAR)[take]
                best[take]=margin[take]
        return result

    missing=np.flatnonzero(q["support"]==0)
    counts=Counter()
    fills,indices=[],[]
    sample_fractions,cell_fractions=[],[]
    for i in missing:
        a,b,c=q["pos"][i]
        lon,lat=np.rad2deg(np.arctan2(b,a)),np.rad2deg(np.arctan2(c,np.hypot(a,b)))
        scale=6371008.8*np.pi/180
        dx,dy=317.5/(scale*np.cos(np.deg2rad(lat))),317.5/scale
        cand=sorted(tree.query(box(lon-dx,lat-dy,lon+dx,lat+dy)))
        # Four extreme points are actual sample centres; a missing corner disproves full support.
        # Central query additionally characterizes measured returns within partial windows.
        xx=lon+dx*np.array([[-1.,1.,-1.,1.,0.]])
        yy=lat+dy*np.array([[1.,1.,-1.,-1.,0.]])
        quick=merge(xx,yy,cand)[0]
        counts["any_chart_intersects_square"]+=int(bool(cand))
        counts["positive_native_center"]+=int(quick[-1]>0)
        counts["at_least_one_corner_or_center_missing"]+=int((quick<=0).any())
        if not partial and (quick[:4]<=0).any():
            continue
        xx,yy=np.meshgrid(lon+np.linspace(-dx,dx,128),lat+np.linspace(dy,-dy,128))
        im=merge(xx,yy,cand)
        cube=im.reshape(32,4,32,4)
        if not partial:
            if (im>0).all():
                indices.append(i)
                fills.append(cube.mean((1,3)))
            continue
        n=(cube>0).sum((1,3))
        measured=n>0
        sample_fractions.append(float(n.sum()/im.size))
        cell_fractions.append(float(measured.mean()))
        if measured.any():
            if (im>0).all():
                out=adapt.ranks(cube.mean((1,3)))
            else:
                means=cube.sum((1,3))[measured]/n[measured]
                out=np.zeros((32,32),dtype=np.float32)
                out[measured]=adapt.ranks(means)
            indices.append(i)
            fills.append(out)
    counts["missing_full_window_rows_checked"]=len(missing)
    counts["adjacent_vh_only_union_full_window"]=len(indices)
    if partial:
        all_rank=np.stack(fills)
        np.savez(DATA/(day+"_partial.npz"),ix=np.array(indices),rank=all_rank)
        with np.load(DATA/(day+"_neighbor.npz")) as neighbor:
            indices_arr=np.asarray(indices)
            lookup=np.searchsorted(indices_arr,neighbor["ix"])
            assert np.array_equal(indices_arr[lookup],neighbor["ix"])
            assert np.array_equal(all_rank[lookup],neighbor["rank"])
        return dict(original_primary_fallback=len(missing),with_any_measured_signal=len(indices),
                    without_any_measurement=len(missing)-len(indices),all_observed_sample_percentiles=np.percentile(sample_fractions,[0,10,25,50,75,90,100]).tolist(),
                    cells_with_observations_percentiles=np.percentile(cell_fractions,[0,10,25,50,75,90,100]).tolist(),
                    geometric_positive_center=counts["positive_native_center"],neighbor_full_windows_replayed=len(lookup))
    if fills:
        np.savez(DATA/(day+"_neighbor.npz"),ix=np.asarray(indices),rank=adapt.ranks(np.stack(fills)))
    return counts


def verify(day):
    with np.load(DATA/(day+".npz"),allow_pickle=False) as f:
        q={k:f[k] for k in f.files}
    events=get_truth(day)
    roles=Counter(k for k,_ in events)
    _,_,area=map_scope(day)
    lock=READ(HERE/"calibration.json")
    result=READ(HERE/f"result_{day}.json")
    report={"legacy_windows_exact":old_window_check(day,q),"by_method":{},"adjacent_support":dict(support_audit(day,q))}
    with np.load(DATA/(day+"_scores.npz"),allow_pickle=False) as s:
        for name in s.files:
            marked=training_rows(events,{**q,"base":s[name]})
            p=s[name]
            marks=[(p[i],k) for i,k in marked]
            all_points=curve(marks,roles["ship"],area)
            previous=result["methods"][name]
            assert all_points[-1]==previous["all_candidates"]
            assert summarize(marks,roles["ship"],area)["interpolated_ap"]==previous["interpolated_AP"]
            info={}
            flags=q["support"]>0
            for cut,threshold in lock["thresholds"][name].items():
                if threshold is None:
                    info[cut]=None
                    continue
                effective=[(i,k) for i,k in marked if p[i]>=threshold]
                info[cut]={key:dict(Counter(k for i,k in effective if bool(flags[i])==status))
                           for key,status in (("measured",True),("original_fallback",False))}
                counts=Counter(k for i,k in effective)
                assert dict(counts)==previous["operating_points"][cut]["breakdown"]
            # On exactly the same measured centres, retain the full registered sea denominator.
            sub,_=mark_scene(events,list(zip(p[flags],q["pos"][flags],q["tile"][flags])))
            info["measured_only_full_reference_AP"]=summarize(sub,roles["ship"],area)["interpolated_ap"]
            info["measured_only_all_candidates"]=curve(sub,roles["ship"],area)[-1]
            report["by_method"][name]=info
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",choices=(CAL,TEST))
    day=parser.parse_args().partial
    if day:
        with np.load(DATA/(day+".npz")) as v:
            q={k:v[k] for k in ("support","pos")}
        a=support_audit(day,q,partial=True)
        WRITE(HERE/f"partial_coverage_{day}.json",a)
        print(day,a,flush=True)
        raise SystemExit
    r={day:verify(day) for day in (CAL,TEST)}
    WRITE(HERE/"verification.json",r)
    for day,result in r.items():
        print(day,result["adjacent_support"],{m:(v["strict"],v["measured_only_full_reference_AP"]) for m,v in result["by_method"].items()})

