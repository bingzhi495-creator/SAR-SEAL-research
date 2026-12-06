"""Audit chart attribution against unchanged 82C1 native support and blind alarms."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import requests
from shapely.geometry import Point
from shapely.ops import unary_union


HERE=Path(__file__).resolve().parent
BLIND=HERE.parent/"wales_82c1_blind_water"
base=runpy.run_path(str(BLIND/"study.py"))
BBOX=(-6.58,51.85,-5.15,52.54)
RADIUS=(120,240,500)
EPOCH=datetime(2020,12,3,18,6,tzinfo=timezone.utc)
WFS="https://ows.emodnet-humanactivities.eu/wfs"
LIGHTS="https://basemap.marine.ie/arcgis/rest/services/Physical/IrishLights/FeatureServer/0/query"
WRECKS="https://gsi.geodata.gov.ie/server/rest/services/Marine/IE_GSI_MI_Shipwrecks_IE_Waters_WGS84_LAT/MapServer/0/query"
QUERIES = {"irish_lights":(LIGHTS,"name,type,MI_ID,validFrom"),
           "infomar_wrecks":(WRECKS,"OBJECTID,SHIPWK_ID,LATITUDE,LONGITUDE,H2ODEPTH_M,DATE_LOSS"),
           "emodnet_platforms":(WFS,"emodnet:platforms"),
           "emodnet_wind":(WFS,"emodnet:windfarms")}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def query(item):
    name,(url,spec)=item
    bbox=",".join(str(x) for x in BBOX)
    if url == WFS:
        params=dict(service="WFS",version="1.0.0",request="GetFeature",typeName=spec,
                    bbox=bbox+",EPSG:4326",srsName="EPSG:4326",outputFormat="application/json",maxFeatures=100)
    else:
        params=dict(f="json",where="1=1",geometry=bbox,geometryType="esriGeometryEnvelope",
                    inSR=4326,outSR=4326,outFields=spec,resultRecordCount=100)
    with requests.get(url,params=params,stream=True,timeout=(10,25)) as q:
        q.raise_for_status()
        body=bytearray()
        for b in q.iter_content(4096):
            body.extend(b)
            if len(body)>180_000:
                raise ValueError("Bound on public catalogue response exceeded")
        endpoint=q.url
    raw=json.loads(body)
    features=raw["features"]
    if (len(features)>=100 or raw.get("exceededTransferLimit") or
        raw.get("numberMatched",len(features))!=len(features)):
        raise ValueError("Catalogue query is incomplete")
    records=[]
    for f in features:
        if url==WFS:
            p=f["properties"]
            lon,lat=f["geometry"]["coordinates"]
            kind="planned" if p.get("status")=="Planned" else "installation_without_2020_confirmation"
            records.append((str(f["id"]),float(lon),float(lat),kind,None))
        elif name=="irish_lights":
            p=f["attributes"]
            kind="modern_registry_floating_aid" if "Buoy" in p["type"] else "modern_registry_fixed_aid"
            g=f["geometry"]
            records.append((str(p["MI_ID"]),float(g["x"]),float(g["y"]),kind,None))
        else:
            p=f["attributes"]
            depth=p["H2ODEPTH_M"]
            loss=p["DATE_LOSS"]
            dated=loss is not None and loss < EPOCH.timestamp() * 1000
            kind="submerged_pre2020_wreck" if dated else "wreck_acquisition_date_unconfirmed"
            records.append((p["SHIPWK_ID"],float(p["LONGITUDE"]),float(p["LATITUDE"]),kind,depth))
    if any(not (BBOX[0]-1e-7<=r[1]<=BBOX[2]+1e-7 and BBOX[1]-1e-7<=r[2]<=BBOX[3]+1e-7) for r in records):
        raise ValueError("Unexpected point or CRS outside the registered search rectangle")
    records.sort()
    return name,records,dict(public_url=endpoint,bytes=len(body),catalog_count=len(records),
                             records_sha256=base["fingerprint"](records))


def registered_geometry(ocean):
    ge=base["geo"]
    src=base["sources"]
    before=load(BLIND/"lock.json")
    with ThreadPoolExecutor(max_workers=3) as pool:
        prod=pool.submit(src.production)
        records=list(pool.map(base["plan_group"],src.GROUPS))
        production=prod.result()
    ge["validate_geometry"](production)
    prior=load(base["GEO"]/"results.json")
    coverage,union,lock=base["plan"](production,records,ocean,prior)
    if lock!=before:
        raise ValueError("Exact existing blinded support changed")
    return coverage,union,lock


def study(ocean):
    original=load(BLIND/"blind.json")
    coverage,union,lock=registered_geometry(ocean)
    if original["lock_sha256"]!=base["fingerprint"](lock):
        raise ValueError("Invalid existing blind hash chain")
    with ThreadPoolExecutor(max_workers=4) as pool:
        catalogs=list(pool.map(query,QUERIES.items()))
    polygon=unary_union([p for p,_,_,_ in coverage])
    xform=base["WGS_LOCAL"]
    refs={}
    locks={}
    for name,records,proof in catalogs:
        refs[name]=[]
        for key,lon,lat,kind,depth in records:
            e,n=xform.transform(lon,lat)
            cell=base["cell_of"](e,n)
            member={k:cell in v for k,v in union.items()}
            refs[name].append((key,e,n,kind,depth,polygon.covers(Point(lon,lat)),member))
        locks[name]=proof
    protocol=dict(parent_blind_fingerprint=base["fingerprint"](original),catalogs=locks,
                  bbox=list(BBOX),radii_m=list(RADIUS),max_compressed_echo_bytes=3_000_000,
                  qualification="An in-support site needs documented above-water infrastructure at the acquisition date before matching can be attributed; submerged wrecks serve solely as spatial coincidence controls.")
    write("lock.json",protocol)
    if sum(x[0] for x in lock["echo_by_object"].values())>protocol["max_compressed_echo_bytes"]:
        raise ValueError("Waveforms exceed registered bound")
    replay,alarm=base["score"](coverage,union,lock)
    if replay != original:
        raise ValueError("Pre-existing blind detector or positions changed")
    out={}
    for name,points in refs.items():
        by_kind={}
        for kind in sorted({r[3] for r in points}):
            entries=[r for r in points if r[3]==kind]
            found={}
            for scope in union:
                eligible=[r for r in entries if r[6][scope]]
                peaks=alarm[scope,"OS_plus_8dB"]
                pairs=[math.hypot(r[1]-q[5],r[2]-q[6]) for r in eligible for q in peaks]
                found[scope]=dict(same_grid_support_sites=len(eligible),
                                  pair_count_within_m={str(m):sum(z<=m for z in pairs) for m in RADIUS},
                                  nearest_pair_m=round(min(pairs),2) if pairs else None,
                                  submerged_survey_depth_min_m=min((r[4] for r in eligible if r[4] is not None),default=None))
            by_kind[kind]=dict(bbox_sites=len(entries),exact_burst_sites=sum(r[5] for r in entries),scope=found)
        out[name]=by_kind
    return dict(lock_fingerprint=base["fingerprint"](protocol),official_public_catalogues=out,
                exact_original_blind_science_output_replayed=True,
                echo_objects=original["echo_objects"],echo_bytes=original["echo_bytes"],
                confirmed_above_water_nonship_2020=0,false_alarm_density=None,
                precision=None,recall=None,coordinates_or_rd_retained=False)


def write(name,value):
    p=HERE/name
    if p.exists() and value!=load(p):
        raise ValueError(f"Existing record differs: {p}")
    p.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ocean",type=Path)
    args=parser.parse_args()
    result=study(args.ocean)
    write("results.json",result)
    print(json.dumps(result,indent=2),flush=True)

