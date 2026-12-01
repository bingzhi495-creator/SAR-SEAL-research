"""Validate time-bracketed maritime contacts using sorted times and geodesic interpolation."""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from pyproj import Geod
from shapely.geometry import Point,shape

from time_brackets import HERE,info,write

EARTH=Geod(ellps="WGS84")


def epoch(t):
    if isinstance(t,str):t=datetime.fromisoformat(t.replace("Z","+00:00"))
    if t.tzinfo is None:t=t.replace(tzinfo=timezone.utc)
    return t.timestamp()


def interpolate(series,stamp,limit):
    seconds=np.array(sorted(series))
    lo=np.searchsorted(seconds,stamp,side="right")-1
    hi=np.searchsorted(seconds,stamp,side="left")
    if lo<0 or hi>=len(seconds) or max(stamp-seconds[lo],seconds[hi]-stamp)>limit:return None
    before,after=series[seconds[lo]],series[seconds[hi]]
    assert len(before)==len(after)==1
    x,y=next(iter(before));u,v=next(iter(after))
    if lo==hi:return Point(x,y),0.
    alpha=(stamp-seconds[lo])/(seconds[hi]-seconds[lo])
    az,_,dist=EARTH.inv(x,y,u,v)
    gx,gy,_=EARTH.fwd(x,y,az,dist*alpha)
    _,_,err=EARTH.inv(gx,gy,x+(u-x)*alpha,y+(v-y)*alpha)
    return Point(gx,gy),abs(err)


def main(project,data):
    name,geom,water,start,end=info(project,data)
    cache=data/HERE.name
    old=json.loads((HERE/"time_brackets.json").read_bytes())
    burst=json.loads((HERE/"burst_brackets.json").read_bytes())
    rows=json.loads((cache/"historical_vertices.json").read_bytes())
    by=defaultdict(lambda:defaultdict(set))
    for i,t,x,y in rows:by[i][epoch(t)].add((x,y))
    assert len(by)==old["distinct_track_keys"] and len(rows)==old["api_vertices"]
    assert sum(geom.covers(Point(x,y)) for _,_,x,y in rows)==old["positions_inside_raw_footprint"]
    assert sum(water.covers(Point(x,y)) for _,_,x,y in rows)==old["positions_inside_norwegian_water"]
    max_err=0.;checks=0
    for label,t in (("first",start),("last",end),("middle",start+(end-start)/2)):
        for limit in (15,30,60,120):
            out=[interpolate(series,epoch(t),limit) for series in by.values()]
            hits=[r for r in out if r is not None]
            max_err=max([max_err]+[r[1] for r in hits])
            counts=(len(hits),sum(geom.covers(r[0]) for r in hits),sum(water.covers(r[0]) for r in hits))
            expected=old["windows"][label][str(limit)]
            assert counts==tuple(expected[k] for k in ("interpolable_in_rectangle","actual_raw_footprint","norwegian_water"))
            checks+=1
    features=json.loads((cache/"instrument_cache"/name/"matched_local.geojson").read_bytes())["features"]
    corroborated={}
    for limit in (15,30,60,120):
        keys=set();groups=set()
        for f in features:
            prop=f["properties"]
            t=(epoch(prop["first_measured_utc"])+epoch(prop["last_estimated_utc"]))/2
            polygon=shape(f["geometry"])
            for i,series in by.items():
                r=interpolate(series,t,limit)
                if r is not None:
                    max_err=max(max_err,r[1])
                    if water.covers(r[0]) and polygon.covers(r[0]):
                        keys.add(i);groups.add(int(prop["index"]))
        assert len(keys)==burst["all_bursts_unique"][str(limit)]
        if limit==30:assert sorted(groups)==burst["groups_with_30sec_reference"]
        corroborated[str(limit)]=len(keys)
    write(HERE/"track_verification.json",dict(checked_global_times_and_widths=checks,burst_count=len(features),
            checked_burst_widths=4,geodesic_and_linear_admissions_equal=True,
            unique_by_window=corroborated,maximum_linear_vs_geodesic_interpolation_m=max_err,
            no_per_vessel_positions_published=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)
