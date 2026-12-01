"""Check exact polygon weights with a separate fixed 5 m quadrature on UTM sea patches."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.ops import unary_union
from measure import HERE,chips_from_archive,load_observations


def raster(chip,exclusion,point,spacing=5):
    frame,wake=chip["frame"],chip["wake"]
    collar=wake.buffer(600).intersection(frame).difference(exclusion)
    west,south,east,north=frame.bounds
    xs=np.arange(np.floor(west/spacing)*spacing+spacing/2,east,spacing)
    ys=np.arange(np.floor(south/spacing)*spacing+spacing/2,north,spacing)
    x,y=np.meshgrid(xs,ys)
    roll=[]
    for geom in (wake.intersection(frame),collar):
        mask=shapely.intersects_xy(geom,x,y)
        pts=shapely.points(x[mask],y[mask])
        chosen=np.zeros(len(pts),bool)
        measurements=np.zeros((len(pts),2))
        dist=np.zeros(len(pts))
        for _,cells,values in chip["observations"]:
            tree=shapely.STRtree(cells)
            # Fixed points exactly on a shared edge would need a native tie policy.
            i,j=tree.query(pts,predicate="intersects")
            assert len(np.unique(i))==len(i)
            k=~chosen[i]
            i,j=i[k],j[k]
            chosen[i]=True
            measurements[i]=values[j]
            dist[i]=shapely.distance(cells,point)[j]
        roll.append([(count.sum()*spacing**2,measurements[count].mean(0))
                     for count in (chosen,chosen&(dist>120),chosen&(dist>240))])
    return [(a[0],b[0],10*np.log10(a[1]/b[1])) for a,b in zip(*roll)]


def main(cache):
    source=json.loads((HERE/"results.json").read_bytes())
    chips,point=chips_from_archive(cache)
    load_observations(chips)
    excl=unary_union([c["wake"] for c in chips]).buffer(120)
    supported=sorted([c for c in chips if c["observations"]],key=lambda s:s["wake"].area)
    diffs=[]
    changes=[]
    area_ratios=[]
    sensitivity=[]
    for chip,item in zip(supported,source["results"],strict=True):
        checks=raster(chip,excl,point(chip))
        for radius,(area,carea,db) in zip(("0","120","240"),checks):
            v=item["first"]["outcomes"][radius]
            reverse=item["reverse"]["outcomes"][radius]
            direct=np.array([v[k]["mean_power_ratio_db"] for k in ("rd","focused")])
            backward=np.array([reverse[k]["mean_power_ratio_db"] for k in ("rd","focused")])
            diffs.extend(abs(direct-db))
            changes.extend(abs(direct-backward))
            area_ratios.extend([abs(area/v["wake_area_m2"]-1),abs(carea/v["control_area_m2"]-1)])
        sensitivity.append(dict(chip=item["chip"],max_reverse_order_difference_db=max(
            abs(item["first"]["outcomes"][r][k]["mean_power_ratio_db"]-item["reverse"]["outcomes"][r][k]["mean_power_ratio_db"])
            for r in ("0","120","240") for k in ("rd","focused"))))
    out=dict(quadrature_spacing_m=5,mean_ratio_pairs_checked=len(diffs),area_entries_checked=len(area_ratios),
             max_abs_difference_in_mean_ratio_db=max(diffs),max_relative_area_difference=max(area_ratios),
             max_difference_if_reverse_observations_db=max(changes),per_chip_observation_order=sensitivity)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    main(p.parse_args().cache)
