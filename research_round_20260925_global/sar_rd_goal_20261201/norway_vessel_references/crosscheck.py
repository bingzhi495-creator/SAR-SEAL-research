"""Compare VMS and historical AIS only at separately reported UTC measurement times."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timedelta
import json
from pathlib import Path
import sys
import numpy as np
from pyproj import Geod
import requests
from shapely.geometry import Point

from audit import HERE,classified
sys.path.insert(0,str(HERE.parent/"north_atlantic_source_check"))
import time_brackets as public

DAY="2024-03-11"
SPHERE=Geod(ellps="WGS84")


def tracks(rows):
    out=defaultdict(lambda:defaultdict(set))
    for k,t,x,y in rows:
        out[k][public.timestamp(t)].add((x,y))
    return out


def additional(cache,ix,t,x,y,bounds=None):
    dest=cache/(f"external_ais_short_{ix}.json" if bounds is None else f"external_ais_region_{ix}.json")
    if dest.exists():return json.loads(dest.read_bytes())
    # Large margin around the admissible 200/500 m association, retaining competing tracks.
    e,_,_=SPHERE.fwd(x,y,90,4000)
    w,_,_=SPHERE.fwd(x,y,270,4000)
    _,n,_=SPHERE.fwd(x,y,0,4000)
    _,s,_=SPHERE.fwd(x,y,180,4000)
    if bounds is not None:w,s,e,n=bounds
    req=dict(bbox=",".join(f"{z:.6f}" for z in (w,s,e,n)),
             start=(t-timedelta(minutes=2)).strftime("%Y%m%d%H%M"),
             end=(t+timedelta(minutes=3)).strftime("%Y%m%d%H%M"),minSpeed=0)
    r=requests.post(public.SERVICE+"/api/ais/positions/within-bbox-time",json=req,timeout=35)
    r.raise_for_status()
    result=r.json()
    assert result["success"] is True
    rows=[v[:4] for v in result["data"]]
    assert all(public.timestamp(v[1]).date()==t.date() and w<=v[2]<=e and s<=v[3]<=n for v in rows)
    dest.write_text(json.dumps(rows,separators=(",",":")),encoding="utf8")
    return rows


def run(project,data):
    cache=data/HERE.name
    name,geom,water,a,b=public.info(project,data)
    t=a+(b-a)/2
    day=datetime.fromisoformat(DAY)
    mid=(t-day).total_seconds()
    with np.load(cache/(DAY+"_sample.npz")) as z:
        tick,lon,lat,who,role=[z[k] for k in ("utc","lon","lat","token","role")]
    inside=np.array([water.covers(Point(x,y)) for x,y in zip(lon,lat)])
    eligible=[]
    for identity in np.unique(who):
        inds=np.flatnonzero((who==identity)&np.array([classified(r)=="fishing_and_harvest" for r in role]))
        left=inds[tick[inds]<mid];right=inds[tick[inds]>mid]
        if not identity or not(len(left) and len(right)):continue
        i=left[np.argmax(tick[left])];j=right[np.argmin(tick[right])]
        gaps=[abs(tick[i]-mid),abs(tick[j]-mid)]
        if max(gaps)>1800 or min(gaps)>300 or not(inside[i] and inside[j]):continue
        for v in (i,j):
            same=inds[tick[inds]==tick[v]]
            assert np.ptp(lon[same])==np.ptp(lat[same])==0
        eligible.append((i,j))
    cached=json.loads((data/"north_atlantic_source_check/historical_vertices.json").read_bytes())
    origin=tracks(cached)
    baseline=public.positions(origin,t,30)
    nominal={k for k,p in baseline.items() if water.covers(p)}
    cat=json.loads((data/"north_atlantic_source_check/reported_types.json").read_bytes())
    assert len(nominal)==4
    cover_start=(a-timedelta(minutes=2)).replace(second=0,microsecond=0)
    cover_stop=(b+timedelta(minutes=3)).replace(second=0,microsecond=0)
    entries=[];matched=set();matched_mid=set();same=0
    for i,pair in enumerate(eligible):
        observed=[]
        for j,v in enumerate(pair):
            utc=day+timedelta(seconds=float(tick[v]))
            if cover_start<=utc-timedelta(seconds=30) and cover_stop>=utc+timedelta(seconds=30):
                bank=origin
                source="original_product_time_cache"
                local_vertex_count=None
            else:
                local=additional(cache,2*i+j,utc,lon[v],lat[v])
                region=additional(cache,2*i+j,utc,lon[v],lat[v],geom.bounds)
                local_vertex_count=len(local)
                bank=tracks(local+region)
                source="additional_short_measurement_window_and_original_rectangle_check"
            pos=public.positions(bank,utc,30)
            ds={k:SPHERE.inv(lon[v],lat[v],pt.x,pt.y)[2] for k,pt in pos.items()}
            out={r:[k for k,d in ds.items() if d<=r] for r in (100,200,500)}
            tag=out[200][0] if len(out[200])==1 else None
            same_time=(utc in bank[tag]) if tag is not None else None
            if tag is not None:
                matched.add(tag)
                if tag in nominal:matched_mid.add(tag)
            observed.append(tag)
            entries.append(dict(endpoint="before" if j==0 else "after",source=source,
                elapsing_seconds_from_product_midpoint=round(abs((utc-t).total_seconds()),1),
                local_four_km_window_vertices=local_vertex_count,
                available_unique_key_time_pairs_in_combined_query=sum(len(v) for v in bank.values()),
                AIS_tracks_time_supported_within_query=len(pos),neighbor_count_100m=len(out[100]),
                neighbor_count_200m=len(out[200]),neighbor_count_500m=len(out[500]),
                unique_200m=tag is not None,matched_AIS_exact_or_interpolated=
                    ("exact_utc_vertex" if same_time else "two_short_brackets") if tag is not None else None,
                belonged_to_original_midpoint_water_set=tag in nominal if tag is not None else None,
                stated_civilian_category_if_unique=public.civilian(cat["known"].get(str(tag),[])) if tag is not None else None))
        same+=int(observed[0] is not None and observed[0]==observed[1])
    result=dict(day=DAY,source_civilian_VMS_platforms=len(eligible),source_report_ends=len(entries),
            original_AIS_candidates_interpolable_at_product_midpoint=len(baseline),original_AIS_norwegian_water=len(nominal),
            unique_200m_matches_at_measured_VMS_times=sum(r["unique_200m"] for r in entries),
            ambiguous_200m_matches=sum(r["neighbor_count_200m"]>1 for r in entries),
            independent_AIS_keys_uniquely_matched=len(matched),original_four_AIS_confirmed_at_a_separate_VMS_time=len(matched_mid),
            same_key_confirmed_on_both_observations=same,endpoint_aggregates=entries,VMS_product_time_direct=False,
            audited_complete_area_km2=0.,actual_detector_error_rate=None)
    (HERE/"crosscheck.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({k:result[k] for k in ("source_report_ends","unique_200m_matches_at_measured_VMS_times",
            "ambiguous_200m_matches","original_four_AIS_confirmed_at_a_separate_VMS_time","same_key_confirmed_on_both_observations")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
