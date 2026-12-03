"""Exact public Capella Aug11/Aug26 metadata, NOAA chart water and CRC-verified AIS."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
from zipfile import ZipFile
import zlib

import numpy as np
import pyarrow.parquet as pq
import requests
import shapely
from shapely.geometry import shape
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "adjacent_maritime_admission"))
import capella_intake as capella
from intake import counts, grab, ARCSIZE
from pyproj import Transformer

CHARTS = {"US5CHSED":256408,"US5CHSFD":206712,"US4SC1CO":299040}
CASELIST = [
 ("Charleston","CAPELLA_C09_SS_CPHD_HH_20240811231944_20240811231958"),
 ("Charleston","CAPELLA_C14_SS_CPHD_HH_20240811040843_20240811040855"),
 ("Savannah","CAPELLA_C10_SS_CPHD_HH_20240811013221_20240811013237"),
 ("Savannah","CAPELLA_C09_SS_CPHD_HH_20240811011137_20240811011154"),
 ("Charleston","CAPELLA_C09_SS_CPHD_HH_20240826182039_20240826182056"),
 ("Charleston","CAPELLA_C09_SS_CPHD_HH_20240826164052_20240826164109"),
]
DAYS = ("2024-08-11","2024-08-26")
BUDGET = 4 * 1024**2

def chart_data(item):
    key,length=item
    link=f"https://charts.noaa.gov/ENCs/{key}.zip"
    with requests.Session() as session:
        session.trust_env=False
        with session.get(link,headers={"Range":f"bytes=0-{length-1}","Accept-Encoding":"identity"},
                         stream=True,timeout=(6,15),allow_redirects=False) as r:
            if (r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes 0-{length-1}/{length}"):
                raise ValueError(f"Exact NOAA {key} extent unavailable, HTTP {r.status_code}")
            data=r.raw.read(length+1)
            assert len(data)==length
    return parse_chart(key, data, link)

def parse_chart(key,data,link):
    import fiona
    from fiona.io import ZipMemoryFile
    length=len(data)
    with ZipFile(BytesIO(data)) as z:
        failed_crc=z.testzip()
        if failed_crc:
            raise ValueError(f'NOAA chart member CRC failed: {failed_crc}')
        product,=[name for name in z.namelist() if name.split("/")[-1]==key+".000"]
    water=[]; obstacles=[]; classes={}
    dictionary=Path(fiona.__file__).resolve().parent / 'gdal_data'
    with fiona.Env(S57_CSV=str(dictionary)), ZipMemoryFile(data) as backing:
        layers=backing.listlayers(path=product)
        for l in ("DEPARE","DRGARE","LNDARE","UNSARE"):
            if l not in layers:
                continue
            areas=[]
            with backing.open(path=product,layer=l,allow_unsupported_drivers=True) as features:
                epsg=features.crs.to_epsg()
                if epsg!=4326:
                    raise ValueError(f"NOAA chart returns unexpected CRS {epsg}")
                for row in features:
                    geom=row["geometry"]
                    if not geom or geom.type not in ("Polygon","MultiPolygon"):
                        continue
                    if l in ("DEPARE","DRGARE"):
                        low=row["properties"].get("DRVAL1")
                        if low is None or low<0:
                            continue
                    pieces=shapely.make_valid(shape(geom))
                    if not pieces.is_empty:
                        areas.append(pieces)
            classes[l]=len(areas)
            (water if l in ("DEPARE","DRGARE") else obstacles).extend(areas)
        editions={}
        if "DSID" in layers:
            with backing.open(path=product,layer="DSID",allow_unsupported_drivers=True) as f:
                entries=list(f)
                if entries:
                    r=entries[0]["properties"]
                    editions={str(k):str(v) for k,v in r.items() if any(t in k for t in ("EDTN","UPDN","ISDT","UADT"))}
    if not water:
        raise ValueError(f'No accepted NOAA depth polygons, layers={layers}, classes={classes}')
    return shapely.union_all(water).difference(shapely.union_all(obstacles)),dict(
        source=link,archive_bytes=length,archive_sha256=hashlib.sha256(data).hexdigest(),
        member=product,checked_zip_crc=True,classes=classes,chart_header=editions,fiona_version=fiona.__version__)

def charleston_water():
    with ThreadPoolExecutor(3) as pool:
        items=list(pool.map(chart_data,CHARTS.items()))
    pol, receipts=zip(*items,strict=True)
    raw=shapely.union_all(pol).intersection(shapely.box(-80.35,32.45,-79.50,33.10))
    planar=transform(Transformer.from_crs(4326,32617,always_xy=True).transform,raw).buffer(-20)
    if planar.is_empty:
        raise ValueError("No qualified chart water")
    return planar, dict(method="NOAA S57 DEPARE or DRGARE with DRVAL1>=0, minus same-chart land and unsurveyed areas; 20m erosion",
       projected_area_km2=planar.area/1e6,charts=list(receipts))

def day_directory():
    state={"ais_body_bytes":0}
    size=43000
    body=grab(ARCSIZE-size,size,time.monotonic()+100,state)
    ptr=body.find(b"PK\x01\x02")
    entries={}
    while ptr>=0 and body[ptr:ptr+4]==b"PK\x01\x02":
        crc,packed,plain=struct.unpack_from("<3I",body,ptr+16)
        a,b,c=struct.unpack_from("<3H",body,ptr+28)
        at=struct.unpack_from("<I",body,ptr+42)[0]
        key=body[ptr+46:ptr+46+a].decode()
        day=key.split("pings_")[-1].split(".")[0]
        if day in DAYS:
            entries[day]=(at,packed,plain,f"{crc:08x}")
        ptr+=46+a+b+c
    assert len(entries)==len(DAYS)
    assert sum(v[1]+73 for v in entries.values())+size<=BUDGET
    return entries,state["ais_body_bytes"]

def day_data(day, spec):
    state={"ais_body_bytes":0,"day":day}
    try:
        start,n,plain,crc=spec
        deadline=time.monotonic()+150
        first=grab(start,30,deadline,state)
        assert first[:4]==b"PK\x03\x04" and struct.unpack_from("<H",first,8)[0]==8
        namelen, extra=struct.unpack_from("<2H",first,26)
        actual=grab(start+30,namelen,deadline,state).decode()
        assert actual==f"year=2024/month=08/pings_{day}.parquet"
        offset=start+30+namelen+extra
        blob=zlib.decompress(grab(offset,n,deadline,state),-15)
        assert len(blob)==plain and zlib.crc32(blob)==int(crc,16)
        names=["mmsi","timestamp","lon","lat","vessel_type","sog","source_file"]
        frame=pq.ParquetFile(BytesIO(blob)).read(columns=names).to_pandas()
        assert set(frame["source_file"])=={f"ais-{day}.csv.zst"}
        state.update(exact_member=[offset,offset+n-1],crc=crc,day_rows=len(frame),member_name=actual)
        return frame,state
    except (AssertionError, ValueError, requests.RequestException, OSError, zlib.error) as err:
        state["terminal"]=type(err).__name__
        return None,state

def assess(port,stem,water,day):
    try:
        (state,nominal,mask,wgs),inputs=capella.assess(port,stem,water,staged_input=True)
        planned=np.asarray(inputs["offsets"],dtype="<i8")
        state["water_source"]=state.pop("census_counties")
        state.update(planned_exact_offsets_sha256=hashlib.sha256(planned.tobytes()).hexdigest(),
                     object_bytes=inputs["object_bytes"],exact_range_count=len(planned))
        frame,reference=day.result()
        state["AIS"]=reference
        if frame is not None:
            state["coverage"]=counts(frame,nominal,mask,wgs,state["pvp_utc"])
        return state
    except Exception as error:
        return dict(port=port,stem=stem,stac=capella.url(stem),waveform_bytes=0,
                    terminal=type(error).__name__,diagnostic=str(error)[:150])

def main():
    capella.CENSUS["Charleston"]=32617
    entries,dir_bytes=day_directory()
    print("Preregistered CRC members",entries,flush=True)
    with ThreadPoolExecutor(10) as pool:
        balt={"Charleston":pool.submit(charleston_water),"Savannah":pool.submit(capella.water,"Savannah")}
        days={k:pool.submit(day_data,k,values) for k,values in entries.items()}
        jobs=[]
        for port,stem in CASELIST:
            value=stem.split("_")[-2][:8]
            date=f"{value[:4]}-{value[4:6]}-{value[6:]}"
            jobs.append(pool.submit(assess,port,stem,balt[port],days[date]))
        cases=[]
        for job in as_completed(jobs):
            state=job.result()
            print("CASE",json.dumps(state,allow_nan=False),flush=True)
            cases.append(state)
        receipts=[f.result()[1] for f in days.values()]
    byte_count=dir_bytes+sum(v["ais_body_bytes"] for v in receipts)
    assert byte_count<=BUDGET
    response=dict(cases=sorted(cases,key=lambda v:v["stem"]),ais_member_receipts=receipts,
         AIS_actual_total_including_directory=byte_count,AIS_budget=BUDGET,
         scope="metadata and coverage preflight, no raw wave or detection scores",metadata_sources=dict(
          charts="https://charts.noaa.gov/ENCs/ENCs.shtml",AIS="https://zenodo.org/records/22169952",
          chart_help="https://nauticalcharts.noaa.gov/learn/encdirect/",
          provider="https://registry.opendata.aws/capella_opendata/"))
    with (HERE/"intake.json").open("x",encoding="utf8") as f:
        json.dump(response,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")

if __name__=="__main__":
    main()
