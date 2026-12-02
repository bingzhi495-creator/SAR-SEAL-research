"""Audit author-day AIS completeness and historical containment; emit only aggregate counts."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import io
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from shapely.geometry import Point,shape
from daily_archive import acquire,DAY
from screen import HERE,km2,list_raw,masks,read,write

PRODUCT="s1b-iw-raw-s-vv-20210922t154939-20210922t155012-028813-03704f.zarr"


def category(value):
    if value==30:return "fishing"
    if value==52:return "tug"
    if 60<=value<=69:return "passenger"
    if 70<=value<=79:return "cargo"
    if 80<=value<=89:return "tanker"
    return "unconfirmed"


def epoch(s):
    return datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()


def date_of(value):
    return datetime.fromtimestamp(value/1000,timezone.utc).isoformat()


def load_day(cache):
    def file(k):
        return io.BytesIO(zlib.decompress((cache/(DAY+"-"+k+".deflate")).read_bytes(),-15))
    types=defaultdict(set)
    meta=0
    for lines in pd.read_csv(file("metadata"),header=None,usecols=[0,2,5],chunksize=100000):
        meta+=len(lines)
        for key,value in lines[[2,5]].drop_duplicates().itertuples(index=False,name=None):
            if pd.notna(value):
                types[int(key)].add(category(int(value)))
    limits=[epoch(DAY+"T15:49:39Z"),epoch(DAY+"T15:50:12Z")]
    positions=[]
    total=valid=day_records=0
    lowest,highest=float("inf"),-float("inf")
    day_start=epoch(DAY+"T00:00:00Z")*1000
    for lines in pd.read_csv(file("location"),header=None,usecols=[0,1,2,3,4],chunksize=200000):
        total+=len(lines)
        lowest=min(lowest,int(lines[1].min()));highest=max(highest,int(lines[1].max()))
        day_records+=int(((lines[1]>=day_start)&(lines[1]<day_start+86400000)).sum())
        finite=np.isfinite(lines[3])&np.isfinite(lines[4])&(np.abs(lines[3])<=180)&(np.abs(lines[4])<=90)
        valid+=int(finite.sum())
        keep=(lines[1]>=(limits[0]-90)*1000)&(lines[1]<=(limits[1]+90)*1000)&finite
        positions.extend(lines.loc[keep].itertuples(index=False,name=None))
    assert valid>0
    by_clock={k:defaultdict(lambda:defaultdict(set)) for k in ("receiver","reported_second")}
    delays=[]
    for sec,ms,k,x,y in positions:
        t=ms/1000
        by_clock["receiver"][int(k)][t].add((x,y))
        if 0<=sec<60:
            generated=(t//60)*60+sec
            generated+=round((t-generated)/60)*60
            delay=t-generated
            if -1<=delay<=5:
                by_clock["reported_second"][int(k)][generated].add((x,y))
            delays.append(delay)
    receipt_rows=sum(sum(len(points) for points in seq.values()) for seq in by_clock["receiver"].values())
    stats=dict(position_file_rows=total,valid_lonlat_rows=valid,rows_with_receiver_utc_on_declared_date=day_records,
        global_file_min_receiver_utc=date_of(lowest),global_file_max_receiver_utc=date_of(highest),
        static_file_rows=meta,static_keys_with_any_parseable_type=len(types),
        global_rows_within_90s_of_acquisition_interval=len(positions),
        receiver_distinct_key_time_positions_in_interval=receipt_rows,
        rows_with_valid_reported_second=len(delays),
        valid_second_rows_within_minus1_to_plus5_s_of_receipt=int(((np.asarray(delays)>=-1)&(np.asarray(delays)<=5)).sum()),
        nearest_epoch_second_receipt_difference_percentiles_s=list(np.percentile(delays,[5,50,95])),
        report_second_wrap="nearest minute; +/- ambiguity across multiple minutes not independently resolved")
    return by_clock,{k:next(iter(v)) for k,v in types.items() if len(v)==1 and "unconfirmed" not in v},stats


def at(ref,time,window):
    active={}
    for ident,series in ref.items():
        ts=sorted(series)
        j=np.searchsorted(ts,time)
        if j==len(ts) or (j==0 and ts[j]!=time):
            continue
        lo,hi=ts[j] if ts[j]==time else ts[j-1],ts[j]
        if max(time-lo,hi-time)>window or len(series[lo])!=1 or len(series[hi])!=1:
            continue
        left=np.asarray(next(iter(series[lo])));right=np.asarray(next(iter(series[hi])))
        active[ident]=left if lo==hi else left+(right-left)*((time-lo)/(hi-lo))
    return active


def counts(points,categories,region):
    inside={k for k,ll in points.items() if region.covers(Point(ll))}
    cats=Counter(categories[k] for k in inside if k in categories)
    return dict(bracketed=len(inside),declared_stable_civilian=sum(cats.values()),other_or_unknown=len(inside)-sum(cats.values()),
                civilian_classes=dict(sorted(cats.items()))),inside


def run(project,data,bursts=None):
    cache=data/HERE.name
    archive=acquire(cache)
    all_clocks,types,day=load_day(cache)
    raw=list_raw(project,data)[PRODUCT]
    water=masks(cache,data)["FIN"]
    parent=raw.intersection(water)
    midpoint=(epoch(DAY+"T15:49:39Z")+epoch(DAY+"T15:50:12Z"))/2
    result=dict(day=DAY,polarisation="VV",nominal_parent_finnish_water_km2=km2(parent),archive=archive,
                civil_definition="unique stable class within all available static reports of the same daily member: 30,52,60–89; mixed, unknown and other types unresolved",
                daily_quality=day,midpoint={})
    for mode,tracks in all_clocks.items():
        for win in (15,30):
            found=at(tracks,midpoint,win)
            result["midpoint"][mode+"_"+str(win)+"s"]=dict(
                broad_interpolable_keys=len(found),entire_parent=counts(found,types,raw)[0],
                finnish_sea_inside_parent=counts(found,types,parent)[0])
    if bursts:
        feature=read(bursts)
        for f in feature["features"]:
            assert f["properties"]["swath"].startswith("IW")
        result["paired_burst_totals"]={}
        for mode,tracks in all_clocks.items():
            for window in (15,30):
                union=set();civil=set();contacts=0;civcontacts=0
                for f in feature["features"]:
                    props=f["properties"]
                    lo=props.get("first_measured_utc",props.get("raw_start"))
                    hi=props.get("last_measured_utc",props.get("last_estimated_utc",props.get("raw_end")))
                    t=(epoch(lo)+epoch(hi))/2
                    region=shape(f["geometry"]).intersection(water)
                    q,keep=counts(at(tracks,t,window),types,region)
                    contacts+=len(keep);civcontacts+=q["declared_stable_civilian"]
                    union.update(keep);civil.update(keep.intersection(types))
                result["paired_burst_totals"][mode+"_"+str(window)+"s"]=dict(catalogue_features=len(feature["features"]),
                    contacts=contacts,declared_civilian_contacts=civcontacts,unique_keys=len(union),
                    unique_civilian_keys=len(civil),classes=dict(Counter(types[k] for k in civil)))
    result["native_rd_object_labels_admitted"]=0
    result["complete_negative_or_area_truth"]=None
    return result


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("project",type=Path);a.add_argument("data",type=Path)
    a.add_argument("--bursts",type=Path)
    v=a.parse_args()
    write(HERE/"finland.json",run(v.project,v.data,v.bursts))

