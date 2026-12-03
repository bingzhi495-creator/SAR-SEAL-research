"""Public Barcelona AIS/ASF metadata admission, with no radar samples or stored AIS."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from urllib3.exceptions import HTTPError
import json, struct, time, zlib

import numpy as np
import pandas as pd
import requests
import shapely
from pyproj import Geod
from shapely.geometry import box, shape

DATE_STEMS = {
    "2024-12-31": (111627167, 3319396, 37072636, 0xF7E7C9D8,
                    "S1A_IW_RAW__0SDV_20241231T060134_20241231T060206_057232_070A23_7391"),
}
ARCHIVE = "https://dataverse.csuc.cat/api/access/datafile/224710"
ARCHIVE_BYTES = 142513424
ASF_API = "https://api.daac.asf.alaska.edu/services/search/param"
PORT = box(2.10, 41.29, 2.30, 41.43)
OFFSHORE = box(2.23, 41.30, 2.33, 41.39)
SELECTION_CAP = 10 * 1024**2
GEOD = Geod(ellps="WGS84")
COLS = ["mmsi", "lat", "lon", "receiver_timestamp", "msg_type", "speed", "ship_type"]
AIS_CLASSES = (30, 31, 32, 36, 37, 52, *range(60, 90))
POSITION_TYPES = (1, 2, 3, 18, 19)
STATIC_CLASS_TYPES = (5, 19, 24)


def json_meta(session, query):
    with session.get(ASF_API, params=query, headers={"Accept-Encoding":"identity"},
                     timeout=(5,10), stream=True, allow_redirects=False) as r:
        r.raise_for_status()
        data = r.raw.read(175001)
    if len(data) > 175000:
        raise ValueError("ASF metadata payload exceeded its cap")
    return json.loads(data)["features"]


def official_burst(case, stem):
    params = dict(platform="Sentinel-1A", intersectsWith=PORT.wkt, output="geojson", maxResults=24,
                  start=case+"T00:00:00Z", end=case+"T23:59:59Z")
    with requests.Session() as s:
        s.trust_env = False
        raw = [f for f in json_meta(s,dict(params,processingLevel="RAW"))
               if f["properties"]["sceneName"] == stem]
        if len(raw) != 1:
            raise ValueError("Exact published Sentinel-1 RAW granule not unique")
        raw=raw[0]
        orbit, datatake = stem.split("_")[-3:-1]
        bursts={}
        for row in json_meta(s,dict(params,processingLevel="BURST")):
            prop=row["properties"]
            if prop.get("polarization") != "VV" or f"_{orbit}_{datatake}_" not in prop["url"]:
                continue
            geometry=shape(raw["geometry"]).intersection(shape(row["geometry"]))
            if geometry.intersection(PORT).is_empty:
                continue
            bursts[prop["sceneName"]]=dict(geometry=geometry, t0=prop["startTime"], t1=prop["stopTime"],
                source_burst_url=prop["url"], area_port=geometry.intersection(PORT), area_offshore=geometry.intersection(OFFSHORE),
                burst_azimuth_time=prop["burst"]["azimuthTime"])
        if not bursts:
            raise ValueError("Matching published VV burst list is empty")
        raw_url=raw["properties"]["url"]
        with s.head(raw_url,headers={"Range":"bytes=0-29"},timeout=(4,7),allow_redirects=False) as r:
            head=dict(status=r.status_code,content_range=r.headers.get("Content-Range"),
                      content_length=r.headers.get("Content-Length"), redirect_host=urlsplit(r.headers.get("Location", "")).hostname)
    return bursts, dict(granule=stem, raw_url=raw_url, raw_interval=[raw["properties"]["startTime"],raw["properties"]["stopTime"]],
                        anonymous_raw_HEAD_range_probe=head)


def zip_range(session, lo, count, max_seconds):
    stop=lo+count-1
    start=time.monotonic()
    b=bytearray()
    for attempt in range(5):
        if len(b)==count or time.monotonic()-start>max_seconds:
            break
        pos=lo+len(b)
        h={"Range":f"bytes={pos}-{stop}","Accept-Encoding":"identity"}
        try:
            with session.get(ARCHIVE,params=None if attempt==0 else {"format":"original"},
                             headers=h,stream=True,timeout=(7,13),allow_redirects=False) as r:
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {pos}-{stop}/{ARCHIVE_BYTES}":
                    raise ValueError(f"UPC exact range status {r.status_code}")
                for part in r.iter_content(4096):
                    if len(b)+len(part)>count:
                        raise ValueError("UPC fragment exceeds exact interval")
                    b.extend(part)
                    if time.monotonic()-start>max_seconds:
                        break
        except (requests.RequestException,HTTPError,ValueError) as exc:
            print(json.dumps(dict(archive_start=lo,section_bytes=count,completed=len(b),error=type(exc).__name__,attempt=attempt+1)),flush=True)
    if len(b)!=count:
        raise TimeoutError(f"UPC range {lo} incomplete after {len(b)} verified bytes")
    print(json.dumps(dict(archive_start=lo,section_bytes=len(b),status=206)),flush=True)
    return bytes(b)


def fetch_partition(span):
    with requests.Session() as session:
        session.trust_env=False
        return zip_range(session, span[0], span[1], 145)


def read_member(case, hdr, compressed, uncompressed, crc):
    with requests.Session() as s:
        s.trust_env=False
        local=zip_range(s,hdr,30,25)
        if local[:4]!=b"PK\x03\x04" or struct.unpack_from("<H",local,8)[0]!=8:
            raise ValueError("UPC data member needs ZIP deflate")
        n,m=struct.unpack_from("<2H",local,26)
        offset=hdr+30+n+m
    parts=[(x,min(offset+compressed-x,524288)) for x in range(offset,offset+compressed,524288)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        body=b"".join(pool.map(fetch_partition,parts))
    print(json.dumps(dict(date=case,completed_member_bytes=len(body),status=206,request_count=len(parts))),flush=True)
    data=zlib.decompress(body,-15)
    if len(data)!=uncompressed or zlib.crc32(data)!=crc:
        raise ValueError("UPC AIS member failed ZIP integrity")
    classes, unknown, result = join_positions(data, case)
    receipt=dict(archive=ARCHIVE,range_start=offset,range_end=offset+compressed-1,
        http_status=206,compressed_bytes=compressed,uncompressed_bytes=uncompressed,
        member_crc32=f"{crc:08x}",archive_range_requests=len(parts)+1,
        receiver_timezone="Europe/Madrid",coordinates_retained=False,join_summary=result)
    return classes,unknown,receipt


def class_family(code):
    """Static code 7x/8x variants carry the same broad cargo/tanker role."""
    if 60 <= code <= 89:
        return code//10*10
    return code


def join_positions(data, case):
    """Separate high-quality dynamic position reports from same-day static class fields."""
    min_lon,min_lat,max_lon,max_lat=PORT.union(OFFSHORE).bounds
    center=pd.Timestamp(case+"T06:01:50Z")
    radius=pd.Timedelta(seconds=185)
    static=defaultdict(set)
    chunks=[]
    total_rows=0
    explicit_tz=False
    local_rows=0
    dated_rows=0
    for frame in pd.read_csv(BytesIO(data),usecols=COLS,chunksize=180000,low_memory=False):
        total_rows+=len(frame)
        for k in ("mmsi","lon","lat","msg_type","speed"):
            frame[k]=pd.to_numeric(frame[k],errors="coerce")
        raw_type=frame.ship_type.astype(str).str.strip()
        frame["ship_type"]=pd.to_numeric(raw_type.str.extract(r"^(\d{2})(?:\.0|\s|:|$)",expand=False),errors="coerce")
        static_rows=frame.loc[frame.msg_type.isin(STATIC_CLASS_TYPES)&frame.mmsi.notna()&
                              frame.ship_type.between(20,99),["mmsi","ship_type"]].drop_duplicates()
        for ident,code in static_rows.itertuples(index=False,name=None):
            static[int(ident)].add(class_family(int(code)))
        local=frame.loc[frame.lon.between(min_lon,max_lon)&frame.lat.between(min_lat,max_lat)&
                        frame.msg_type.isin(POSITION_TYPES)&frame.mmsi.notna()].copy()
        local_rows+=len(local)
        if local.empty:
            continue
        values=local.receiver_timestamp.astype(str).str.strip().str.replace(r"\bUTC(?=[+-])","",regex=True)
        times=pd.to_datetime(values,errors="coerce",utc=False)
        if times.dt.tz is None:
            times=times.dt.tz_localize("Europe/Madrid",ambiguous="NaT",nonexistent="NaT")
        else:
            explicit_tz=True
        local["utc"]=times.dt.tz_convert("UTC")
        dated_rows+=int(local.utc.notna().sum())
        in_window=local.utc.between(center-radius,center+radius)
        if in_window.any():
            chunks.append(local.loc[in_window,["mmsi","lat","lon","speed","utc"]])
    positions=pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=["mmsi","lat","lon","speed","utc"])
    positions["mmsi"]=positions.mmsi.astype("int64")
    lookup={ident:next(iter(codes)) for ident,codes in static.items() if len(codes)==1}
    positions["ship_type"]=positions.mmsi.map(lookup)
    uncertain=positions.ship_type.isna()
    conflicting=positions.mmsi.isin({ident for ident,codes in static.items() if len(codes)>1})
    valid=positions.ship_type.isin(AIS_CLASSES)
    civilian=positions.loc[valid].copy()
    unknown=positions.loc[uncertain&~conflicting].assign(ship_type=-1)
    note=dict(member_rows=total_rows,asf_region_position_rows=local_rows,
              parsed_timestamp_rows=dated_rows,timestamp_aware_in_csv=explicit_tz,
              distinct_static_class_identities=len(static),position_window_rows=len(positions),
              confirmed_civil_position_window_rows=len(civilian),unknown_class_position_window_rows=len(unknown),
              position_window_rows_with_class_conflict=int(conflicting.sum()))
    return civilian,unknown,note


def score_area(frame, area, t0, t1):
    if area.is_empty:
        return dict(empty_geometry=True), set()
    start,stop=map(pd.Timestamp,(t0,t1)); center=start+(stop-start)/2
    counts={k:set() for k in ("direct","nearest_30s","bracket_60s","moving")}
    for ident, rows in frame.groupby("mmsi",sort=False):
        if rows.ship_type.nunique()!=1:
            continue
        rows=rows.sort_values("utc")
        if rows.groupby("utc")["lat"].nunique().max()>1 or rows.groupby("utc")["lon"].nunique().max()>1:
            continue
        rows=rows.drop_duplicates(subset="utc")
        covers=np.asarray(shapely.covers(area,shapely.points(rows.lon,rows.lat)))
        direct=rows.loc[covers & rows.utc.between(start,stop)]
        nearby=rows.loc[covers & ((rows.utc-center).abs()<=pd.Timedelta(seconds=30))]
        if len(direct): counts["direct"].add(ident)
        if len(nearby):
            counts["nearest_30s"].add(ident)
            pos=(nearby.utc-center).abs().idxmin()
            if nearby.loc[pos,"speed"]>=1 and nearby.loc[pos,"speed"]<=50:
                counts["moving"].add(ident)
        a=rows.loc[rows.utc<center]
        b=rows.loc[rows.utc>center]
        if len(a) and len(b):
            a,b=a.iloc[-1],b.iloc[0]
            ka,kb=(center-a.utc).total_seconds(),(b.utc-center).total_seconds()
            if max(ka,kb)>60:
                continue
            az,_,distance=GEOD.inv(a.lon,a.lat,b.lon,b.lat)
            speed=distance/(ka+kb)*3600/1852
            if speed>50:
                continue
            lon,lat,_=GEOD.fwd(a.lon,a.lat,az,distance*ka/(ka+kb))
            if shapely.covers(area,shapely.Point(lon,lat)):
                counts["bracket_60s"].add(ident)
                if min(a.speed,b.speed,speed)>=1 and max(a.speed,b.speed)<=50:
                    counts["moving"].add(ident)
    tight=counts["direct"]|counts["nearest_30s"]|counts["bracket_60s"]
    return dict(**{k:len(v) for k,v in counts.items()},distinct_tight=len(tight)), tight


def run(case, spec):
    offset,n,m,crc,stem=spec
    bursts, radar=official_burst(case,stem)
    civilian, unknown, archive=read_member(case,offset,n,m,crc)
    result={}
    for bid,b in bursts.items():
        fields={x:b[x] for x in ("t0","t1","source_burst_url","burst_azimuth_time")}
        for k in ("area_port","area_offshore"):
            c,_=score_area(civilian,b[k],b["t0"],b["t1"])
            u,_=score_area(unknown,b[k],b["t0"],b["t1"])
            fields[k]=dict(confirmed_civil=c, class_unknown=u)
        result[bid]=fields
    return dict(date=case,radar=radar,reference=archive,counts=result,signal_read_bytes=0,images_read=False)


if __name__=="__main__":
    if sum(x[1]+30 for x in DATE_STEMS.values())>SELECTION_CAP:
        raise ValueError("Two relevant public members exceed the allowed AIS cap")
    with ThreadPoolExecutor(max_workers=2) as pool:
        future={d:pool.submit(run,d,s) for d,s in DATE_STEMS.items()}
        for date,job in future.items():
            try: print(json.dumps(job.result(),default=str),flush=True)
            except (requests.RequestException,HTTPError,ValueError,TimeoutError,AssertionError) as e:
                print(json.dumps(dict(date=date,terminal=type(e).__name__,reason=str(e)[:100])),flush=True)
