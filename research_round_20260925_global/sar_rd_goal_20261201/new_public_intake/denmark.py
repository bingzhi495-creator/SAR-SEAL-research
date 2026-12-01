"""Audit aggregate civilian AIS support at one archived acquisition, without publishing reports."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from urllib.request import Request, urlopen
import zipfile

import pandas as pd
from shapely.geometry import Polygon, Point
from shapely.prepared import prep
from catalog import HERE, save

AIS="http://aisdata.ais.dk/2024/aisdk-2024-04-03.zip"
DATE="20240403t052434"
KINDS={"Cargo","Passenger","Tanker","Fishing","Tug"}


def archive():
    dest=HERE/"private/aisdk-2024-04-03.zip"
    if dest.exists():
        return dest
    with urlopen(Request(AIS,headers={"Range":"bytes=0-0"}),timeout=40) as info:
        total=int(info.headers["Content-Range"].split("/")[-1])
    span=4<<20
    def block(offset):
        end=min(total,offset+span)-1
        for attempt in range(3):
            try:
                req=Request(AIS+"?part="+str(offset),headers={"Range":f"bytes={offset}-{end}"})
                with urlopen(req,timeout=90) as reply:
                    if reply.headers.get("Content-Range")!=f"bytes {offset}-{end}/{total}":
                        raise ValueError("Unexpected HTTP range")
                    buf=reply.read()
                    if len(buf)!=end-offset+1:raise ValueError("Truncated range")
                    return buf
            except (TimeoutError,OSError):
                if attempt==2:raise
    pending=dest.with_suffix(".partial")
    with pending.open("wb") as f,ThreadPoolExecutor(max_workers=8) as pool:
        for buf in pool.map(block,range(0,total,span)):f.write(buf)
    os.replace(pending,dest)
    return dest


def main():
    items=json.loads((HERE/"private/footprints.json").read_text())
    row,=[v for k,v in items.items() if DATE in k]
    polygon=prep(Polygon(row["points"][0]))
    obs=defaultdict(list)
    start=pd.to_datetime(row["product"].split("_")[5],format="%Y%m%dT%H%M%S")
    finish=pd.to_datetime(row["product"].split("_")[6],format="%Y%m%dT%H%M%S")
    mid=start+(finish-start)/2
    nrows=0
    with zipfile.ZipFile(archive()) as z:
        filename,=[n for n in z.namelist() if n.endswith(".csv")]
        with z.open(filename) as f:
            columns=["# Timestamp","Type of mobile","MMSI","Latitude","Longitude","Ship type"]
            for df in pd.read_csv(f,usecols=columns,dtype=str,chunksize=100000,encoding="utf-8-sig",
                                  encoding_errors="replace",keep_default_na=False):
                nrows+=len(df)
                t=df["# Timestamp"]
                sel=(t>="03/04/2024 05:23:00")&(t<="03/04/2024 05:27:00")&df["Ship type"].isin(KINDS)
                for _,r in df.loc[sel].iterrows():
                    try: lon,lat=float(r["Longitude"]),float(r["Latitude"])
                    except ValueError:continue
                    if r["Type of mobile"] not in ("Class A","Class B") or not polygon.contains(Point(lon,lat)):continue
                    moment=pd.to_datetime(r["# Timestamp"],format="%d/%m/%Y %H:%M:%S")
                    obs[r["MMSI"]].append((moment,r["Ship type"],lon,lat))
        crc=z.getinfo(filename).CRC
    brackets=Counter()
    within=set()
    before_after={}
    for ident,records in obs.items():
        records.sort()
        if any(start<=t<=finish for t,_,_,_ in records):within.add(ident)
        for seconds in (15,30,60):
            left=[v for v in records if 0<=(mid-v[0]).total_seconds()<=seconds]
            right=[v for v in records if 0<=(v[0]-mid).total_seconds()<=seconds]
            if left and right:
                brackets[seconds]+=1
                if seconds==30:before_after[ident]=[left[-1],right[0]]
    save(HERE/"private/bracket_local.json",[[[v[0].isoformat(),v[1],v[2],v[3]] for v in pair] for pair in before_after.values()])
    save(HERE/"ais_support.json",dict(official_archive=AIS,archive_bytes=archive().stat().st_size,
         uncompressed_member_crc32=f"{crc:08x}",rows_streamed_through_zip_crc=nrows,product=row["product"],
         footprint="NASA CMR whole IW RAW product",eligible_types=sorted(KINDS),
         observed_within_raw_start_stop=len(within),time_midpoint_utc=mid.isoformat(),bracketed_both_sides_seconds=dict(brackets),
         classified_type_at_nearest_before=Counter(v[0][1] for v in before_after.values()),complete_truth=False))


if __name__=="__main__":main()
