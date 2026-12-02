"""Count historical reports inside the common product footprint. No identities or positions saved."""
from collections import defaultdict
from datetime import datetime,timedelta
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point,shape
from shapely.ops import transform,unary_union
from catalogue import HERE,CACHE,admit,sys
from pyproj import CRS,Transformer
from reference import category

NOAA="https://chs.coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_11_28.zip"
WATER="https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/"


def archive():
    dest=CACHE/"AIS_2024_11_28.zip"
    if not dest.exists():
        tmp=dest.with_suffix(".partial")
        with admit.S.get(NOAA+"?source=historical-full",stream=True,timeout=(15,90)) as rr:
            rr.raise_for_status();assert rr.status_code==200
            with tmp.open("wb") as f:
                for chunk in rr.iter_content(1048576):f.write(chunk)
        assert tmp.stat().st_size==332018950;tmp.replace(dest)
    assert dest.stat().st_size==332018950
    return dest


def chart(geometry):
    from pathlib import Path
    sys.path.insert(0,str(HERE.parents[1]/"phase_history_rd/deps"))
    import shapefile
    t=Transformer.from_crs(4326,5070,always_xy=True).transform
    extent=transform(t,shapely.segmentize(geometry,.0001));wet=[]
    for code in ["34013","34017","34039","36085"]:
        nm=f"tl_2024_{code}_areawater"
        data=admit.get(WATER+nm+".zip",CACHE/(nm+".zip"),cap=10_000_000)[0]
        with ZipFile(BytesIO(data)) as z:
            assert z.testzip() is None
            ref=CRS.from_wkt(z.read(nm+".prj").decode())
            assert ref.to_epsg()==4269
            cv=Transformer.from_crs(ref,5070,always_xy=True).transform
            rdr=shapefile.Reader(shp=BytesIO(z.read(nm+".shp")),shx=BytesIO(z.read(nm+".shx")))
            for obj in rdr.iterShapes(bbox=geometry.bounds):
                geom=shapely.make_valid(shape(obj.__geo_interface__))
                wet.append(transform(cv,geom).intersection(extent))
    result=unary_union(wet)
    assert 0<result.area<extent.area
    return t,result


def run():
    j=json.loads((HERE/"catalogue.json").read_bytes())["historical_commercial_pair"]
    mid=datetime.fromisoformat(j["start_utc"].replace("Z","+00:00"))+timedelta(seconds=float(np.mean(j["tx_first_last_s"])))
    t=mid.timestamp();left=(mid-timedelta(seconds=123)).strftime("%Y-%m-%dT%H:%M:%S")
    right=(mid+timedelta(seconds=123)).strftime("%Y-%m-%dT%H:%M:%S")
    geo=shape(json.loads((CACHE/"newark/common_geometry.geojson").read_bytes()))
    project,wet=chart(geo);west,south,east,north=geo.bounds
    tracks=defaultdict(list);parsed=0
    with ZipFile(archive()) as z:
        member,=z.infolist();assert member.filename=="AIS_2024_11_28.csv"
        with z.open(member) as f:
            for part in pd.read_csv(f,usecols=["MMSI","LAT","LON","BaseDateTime","VesselType"],chunksize=220000):
                parsed+=len(part)
                limits=part.BaseDateTime.between(left,right) & part.LAT.between(south-.025,north+.025) & part.LON.between(west-.025,east+.025)
                for ix,ts,x,y,code in part.loc[limits,["MMSI","BaseDateTime","LON","LAT","VesselType"]].itertuples(index=False,name=None):
                    if pd.isna(ix): continue
                    cat=category(int(code)) if pd.notna(code) else "unconfirmed"
                    tracks[ix].append((datetime.fromisoformat(ts+"+00:00").timestamp(),(x,y),cat))
    counts={str(n):dict(nominal=0,charted_water=0,max_endpoint_deltas=[],bracket_gaps=[]) for n in (1,5,15,30,60,120)}
    # Direct, un-interpolated reports are evaluated separately, after the bracketing-only intake.
    # These tolerances depend only on the one-second source display and actual aperture duration.
    duration=j["tx_first_last_s"][1]-j["tx_first_last_s"][0]
    direct={name:dict(half_window_s=lim,nominal=0,charted_water=0) for name,lim in
            (("within_half_second",.5),("within_one_second",1.),("inside_acquired_tx_interval",duration/2))}
    for records in tracks.values():
        names={s[2] for s in records}
        if len(names)!=1 or "unconfirmed" in names:continue
        pos=defaultdict(set)
        for ts,p,_ in records:pos[ts].add(p)
        if any(len(v)!=1 for v in pos.values()):continue
        times=np.array(sorted(pos))
        nearest=min(times,key=lambda v:(abs(v-t),v))
        observed=next(iter(pos[nearest]))
        if geo.covers(Point(observed)):
            charted=wet.covers(Point(*project(*observed)))
            for values in direct.values():
                if abs(nearest-t)<=values["half_window_s"]:
                    values["nominal"]+=1;values["charted_water"]+=int(charted)
        i=times.searchsorted(t)
        if i==0 or i==len(times):continue
        before,after=times[i-1:i+1];l,r=t-before,after-t
        p=np.array(next(iter(pos[before])));q=np.array(next(iter(pos[after])))
        xy=p+(q-p)*(l/(l+r))
        if not geo.covers(Point(xy)):continue
        charted=wet.covers(Point(*project(*xy)))
        for n,summary in counts.items():
            if max(l,r)>int(n):continue
            summary["nominal"]+=1
            if charted:
                summary["charted_water"]+=1
                summary["max_endpoint_deltas"].append(max(l,r));summary["bracket_gaps"].append(l+r)
    for val in counts.values():
        for name in ("max_endpoint_deltas","bracket_gaps"):
            numbers=val.pop(name)
            val[name+"_s_min_median_max"]=[float(q) for q in np.quantile(numbers,[0,.5,1])] if numbers else None
    info=dict(source=NOAA,utc=mid.isoformat(),bracket_each_side_s=counts,nearest_direct_report=direct,source_day_rows_read=parsed,
              daily_member_size=member.file_size,daily_member_crc32=f"{member.CRC:08x}",
              chart_source=WATER,counties=["34013","34017","34039","36085"],common_charted_water_km2=wet.area/1e6,
              reference_unit="Unique stable civilian class broadcast with unambiguous bracketing observations interpolated to full-collect midpoint",
              primary_rule="60 seconds on each side, fixed before opening radar detections; tighter brackets shown to expose sampling limits.",
              exact_position_measurement_at_radar_time=None,ground_resolution_masks=None,
              negative_truth_complete=False,radar_precision=None,verified_false_alarm_density=None,
              caveat="Inventory is partial. Reported and interpolated ship antenna positions are distinct from actual RD image-pixel labels. Image search extent and geometrically scorable search area have not been measured in this intake.")
    (HERE/"coincidence.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
