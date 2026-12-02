"""Independently verify full-aperture counts and measure earlier chart-water overlap."""
from collections import Counter
from hashlib import sha256
import json
import pandas as pd
import numpy as np
from shapely.geometry import Point, shape
from acquire import HERE, PRIVATE, intake
from complete import DAY

def run():
    read=lambda p:json.loads(p.read_bytes())
    result=read(HERE/"complete_references.json")
    common=shape(read(PRIVATE/"newark/common_geometry.geojson"))
    previous=shape(read(intake.PRIVATE/"newark/common_geometry.geojson"))
    project,water=intake.water(common)
    _,previous_water=intake.water(previous)
    mid=pd.Timestamp(result["utc_full_aperture_midpoint"])
    radar=read(HERE/"radar.json")
    first,last=[pd.Timestamp(radar["start_utc"])+pd.to_timedelta(s,unit="s") for s in radar["tx_first_last_s"]]
    lo=(mid.floor("s")-pd.Timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    hi=(mid.floor("s")+pd.Timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    columns=["mmsi","base_date_time","latitude","longitude","vessel_type"]
    xmin,ymin,xmax,ymax=common.bounds
    count=Counter();parts=[]
    for f in pd.read_csv(DAY,compression="zstd",usecols=columns,chunksize=100000,dtype={"mmsi":"string"}):
        count["all"]+=len(f)
        window=f[f.base_date_time.between(lo,hi)]
        count["time"]+=len(window)
        area=window[window.latitude.between(ymin-.04,ymax+.04) & window.longitude.between(xmin-.04,xmax+.04)]
        if len(area):parts.append(area)
    local=pd.concat(parts)
    tally={rule:{"common":0,"water":Counter()} for rule in result["counts"]}
    for _,one in local.groupby("mmsi"):
        one=one.drop_duplicates().sort_values("base_date_time")
        classes=set()
        for v in one.vessel_type.fillna(-1).astype(int):
            sets={"fishing":[30],"tug_towing":[31,32,52],"passenger":range(60,70),"cargo":range(70,80),"tanker":range(80,90)}
            classes.add(next((k for k,values in sets.items() if v in values),"unconfirmed"))
        if len(classes)!=1 or "unconfirmed" in classes or not one.base_date_time.is_unique:continue
        times=pd.to_datetime(one.base_date_time,utc=True)
        before=np.flatnonzero(times.le(mid).values);after=np.flatnonzero(times.gt(mid).values)
        coords=one[["longitude","latitude"]].to_numpy()
        for rule,t in tally.items():
            if rule=="direct":
                legal=np.flatnonzero(times.between(first,last).values)
                if not len(legal):continue
                index=min(legal,key=lambda i:abs(times.iloc[i]-mid))
                p=coords[index]
            else:
                if not len(before) or not len(after):continue
                a,z=before[-1],after[0]
                left=(mid-times.iloc[a]).total_seconds();right=(times.iloc[z]-mid).total_seconds()
                if max(left,right)>int(rule):continue
                p=(coords[a]*right+coords[z]*left)/(left+right)
            if common.covers(Point(p)):
                t["common"]+=1
                if water.covers(Point(project(*p))):t["water"][next(iter(classes))]+=1
    cov=result["coverage"]
    assert count["all"]==cov["scanned_complete_rows"] and count["time"]==cov["matching_time_rows"]
    assert len(local)==cov["time_and_padded_bbox_rows"] and local.mmsi.nunique()==cov["padded_local_distinct_keys"]
    for key,t in tally.items():
        r=result["counts"][key]
        assert t["common"]==r["nominal"] and sum(t["water"].values())==r["water"] and dict(t["water"])==r["common_water_categories"]
    verified=dict(independent_csv_parser="pandas",daily_and_time_counts_equal=True,
        full_aperture_reference_counts_and_civil_classes_equal=4,
        previous_january_chart_water_km2=previous_water.area/1e6,current_january_chart_water_km2=water.area/1e6,
        shared_january_chart_water_km2=water.intersection(previous_water).area/1e6,
        resumed_source_integrity="official whole-object MD5, per-range MD5 and complete checksummed frame",
        already_seen_or_protected_dates_scored=False)
    (HERE/"reference_verification.json").write_text(json.dumps(verified,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    run()

