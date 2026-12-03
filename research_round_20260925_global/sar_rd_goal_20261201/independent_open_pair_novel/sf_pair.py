"""Read public Bay acquisitions and spatially indexed independent NOAA AIS points."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pyarrow.parquet as pq
from boston_pair import aggregate, get, mapped_water, projected_area, radar_identity

ROOT="https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/"
MANIFEST="https://fused-asset.s3.amazonaws.com/data/ais/ais_multiday_ingest_v1/h3/_manifest.json"
FETCH="https://www.fused.io/server/v1/h3/query"
H3="s3://fused-asset/data/ais/ais_multiday_ingest_v1/h3/"
SCENES={
    "sf_dec04_morning":("fce4289d-919e-469f-a110-9607cb00db00","2024-12-04-06-42-14_UMBRA-10"),
    "sf_dec04_evening":("793c6d97-6194-485a-a7cc-5ef70d07654e","2024-12-04-18-57-35_UMBRA-09"),
    "sf_dec05":("6825f00e-506f-46af-bf8d-7519847b390c","2024-12-05-19-11-11_UMBRA-08"),
    "sf_dec06":("83e4d59b-1b84-4b13-aece-a75a56e71a8c","2024-12-06-06-48-36_UMBRA-10"),
}

COLUMNS=["MMSI","BaseDateTime","LAT","LON","SOG","VesselType"]

def one(item):
    case,(job,stem)=item
    try:
        outline,interval,radar=radar_identity(ROOT+f"{job}/{stem}/{stem}")
    except Exception as exc:
        return case,dict(state="source_geometry_unverified",reason=type(exc).__name__)
    print(case,radar["core_name"],radar["tx_ref_times_utc"],radar["geometry_area_km2"],flush=True)
    a,b=interval
    mid=a+(b-a)/2
    low,high=mid-timedelta(seconds=180),mid+timedelta(seconds=180)
    bbox=outline.buffer(.018).bounds
    query=dict(path=H3,min_lng=bbox[0],min_lat=bbox[1],max_lng=bbox[2],max_lat=bbox[3],contain="overlap",
               time_min=low.isoformat(),time_max=high.isoformat(),columns=COLUMNS)
    try:
        binary=get(FETCH,180_000,query)
        table=pq.read_table(BytesIO(binary),columns=COLUMNS)
    except Exception as exc:
        return case,dict(state="ais_unverified",radar=radar,reason=type(exc).__name__)
    tracks=defaultdict(set)
    found=0
    times=[]
    for row in table.to_pylist():
        now=row["BaseDateTime"]
        now=(now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc))
        if not low<=now<=high or not all(row[s] is not None for s in ("MMSI","LAT","LON")):
            continue
        found+=1
        times.append(now)
        code=int(row["VesselType"]) if row["VesselType"] is not None else -1
        rate=float(row["SOG"]) if row["SOG"] is not None else 0
        tracks[row["MMSI"]].add((now.timestamp(),float(row["LON"]),float(row["LAT"]),code,rate))
    reader=dict(source=FETCH,path=H3,response_rows=table.num_rows,valid_requested_time_rows=found,
                response_bytes=len(binary),response_sha256=sha256(binary).hexdigest(),date=str(a.date()),
                window_utc=(low.isoformat(),high.isoformat()),
                actual_utc=[min(times).isoformat(),max(times).isoformat()] if times else None)
    try:
        water,wr=mapped_water(outline)
        wr["common_charted_water_km2"]=projected_area(water,outline.centroid.y,outline.centroid.x)
    except Exception as exc:
        water=None
        wr=dict(reason=type(exc).__name__,common_charted_water_km2=None)
    return case,dict(radar=radar,ais=reader,water=wr,refs=aggregate(tracks,outline,water,interval))


if __name__=="__main__":
    manifest=get(MANIFEST,160_000)
    dates=json.loads(manifest)["folder_rows"]
    assert set(f"date={code[1][:10]}" for code in SCENES.values()) <= set(dates)
    with ThreadPoolExecutor(4) as pool:
        evidence=dict(pool.map(one,SCENES.items()))
    summary=dict(scenes=evidence,source_manifest_sha256=sha256(manifest).hexdigest(),
                 indexed_dates=len(dates),individual_positions_saved=0,full_rd_scored=False)
    with Path(__file__).with_name("sf_pair.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(summary),flush=True)
