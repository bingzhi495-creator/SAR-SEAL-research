"""Read public port observations and compare them to exact ASF RAW clocks."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import openpyxl
import requests
from shapely.geometry import Point, Polygon


BOOK = ("https://raw.githubusercontent.com/aalvarell/ship-movement-dataset-21-22/"
        "7f18ad9f05ac15e3d5a3ebab3ce8e9937153c9c6/GEAMA_Shipmotion_MetOcen_DataBase.xlsx")
API = "https://cmr.earthdata.nasa.gov/search/granules.json"
COLLECTION = "C1214470561-ASF"
PORT = Point(-8.5204,43.3478)
BOUNDING_BOX = "-8.57,43.32,-8.48,43.39"
TARGET_SUFFIXES = ("70BE","94A4")


def fetch(url, cap, **params):
    with requests.get(url,params=params,timeout=(8,18),stream=True,auth=lambda r:r,
                      headers={"Accept-Encoding":"identity"}) as resp:
        resp.raise_for_status()
        data = resp.raw.read(cap+1,decode_content=True)
        meta = dict(bytes=len(data),status=resp.status_code,source=url)
        if "CMR-Hits" in resp.headers:
            meta["hits"] = int(resp.headers["CMR-Hits"])
    if len(data)>cap:
        raise ValueError("Public response exceeded read budget")
    return data,meta


def utc(text):
    return datetime.fromisoformat(text.replace("Z","+00:00"))


def distance(a, start, end):
    return max(0.,(a-end).total_seconds(),(start-a).total_seconds())


def poly(item):
    coordinates = [float(x) for x in max((g for p in item["polygons"] for g in p),key=len).split()]
    return Polygon([(lon,lat) for lat,lon in zip(coordinates[::2],coordinates[1::2],strict=True)])


def catalogue(window):
    body,info = fetch(API,900000,collection_concept_id=COLLECTION,bounding_box=BOUNDING_BOX,
                      temporal=window,page_size=500)
    results = json.loads(body)["feed"]["entry"]
    if info["hits"]!=len(results):
        raise ValueError("Incomplete catalogue page")
    relevant = [r for r in results if "_IW_RAW_" in r["title"] and poly(r).intersects(PORT.buffer(.015))]
    return relevant,info


def anonymous(item):
    path, = [link["href"] for link in item["links"]
             if urlsplit(link.get("href","")).netloc=="datapool.asf.alaska.edu" and link["href"].endswith(".zip")]
    with requests.get(path,headers={"Range":"bytes=0-0","Accept-Encoding":"identity"},stream=True,
                      timeout=(8,18),auth=lambda r:r) as resp:
        return dict(product=item["producer_granule_id"],concept=item["id"],archive=path,
                    status_chain=[r.status_code for r in resp.history]+[resp.status_code],
                    content_range=resp.headers.get("Content-Range"),scientific_bytes_delivered=bool(resp.status_code==206))


def run():
    body,book = fetch(BOOK,100000)
    book["sha256"] = sha256(body).hexdigest()
    with BytesIO(body) as f:
        workbook = openpyxl.load_workbook(f,read_only=True,data_only=True)
        records = set()
        sheets = {}
        for sheet in workbook.worksheets:
            header,*rows = sheet.values
            assert header[:4]==("ship","type","time","zone")
            rows = [r for r in rows if r[0] is not None]
            assert all(isinstance(r[2],datetime) and r[2].tzinfo is None and r[2].minute==0 for r in rows)
            sheets[sheet.title]=len(rows)
            records.update((r[0],r[2],r[3]) for r in rows)
        workbook.close()
    actual,info = catalogue("2021-04-01T00:00:00Z,2022-04-23T23:59:59Z")
    zero,zero_info = catalogue("1999-01-01T00:00:00Z,1999-01-02T23:59:59Z")
    assert len(actual)==92 and not zero and zero_info["hits"]==0
    targets = [r for r in actual if r["producer_granule_id"].endswith(TARGET_SUFFIXES)]
    assert len(targets)==2
    utc_trials = {}
    for label,clock in (("literal_utc",timezone.utc),("madrid_civil",ZoneInfo("Europe/Madrid"))):
        local = {(who,date.replace(tzinfo=clock).astimezone(timezone.utc),zone) for who,date,zone in records}
        deltas = [distance(t,utc(e["time_start"]),utc(e["time_end"])) for e in actual for _,t,_ in local]
        interval_scenarios = {}
        for convention,offset in (("start",0),("center",30),("end",60)):
            records_in_nominal_hour = 0
            product_overlap = 0
            for item in actual:
                start,end=utc(item["time_start"]),utc(item["time_end"])
                matched = sum(t-timedelta(minutes=offset)<=end
                              and start<=t+timedelta(minutes=60-offset) for _,t,_ in local)
                records_in_nominal_hour += matched
                product_overlap += bool(matched)
            interval_scenarios[convention] = dict(row_product_pairs=records_in_nominal_hour,
                                                   overlapping_raw_products=product_overlap)
        bracket = {}
        for e in targets:
            start,end=utc(e["time_start"]),utc(e["time_end"])
            memberships = {(who,zone) for who,_,zone in local}
            supported = 0
            for who, zone in memberships:
                stamps={t for k,t,j in local if (k,j)==(who,zone)}
                before=[t for t in stamps if timedelta(0)<=start-t<=timedelta(hours=1)]
                after=[t for t in stamps if timedelta(0)<=t-end<=timedelta(hours=1)]
                supported+=any(b-a==timedelta(hours=1) for a in before for b in after)
            bracket[e["producer_granule_id"]] = supported
        utc_trials[label] = dict(comparisons=len(deltas),nearest_seconds=min(deltas),
                                 padded_180=sum(v<=180 for v in deltas),padded_900=sum(v<=900 for v in deltas),
                                 padded_1800=sum(v<=1800 for v in deltas),consecutive_same_berth_hour_brackets=bracket,
                                 hypothetical_hour_interval_overlap=interval_scenarios)
    with ThreadPoolExecutor(max_workers=2) as pool:
        access=list(pool.map(anonymous,targets))
    assert all(row["status_chain"]==[307,302,401] and row["content_range"] is None for row in access)
    return dict(workbook=book,motion_sheet_rows=sheets,vessels=len({r[0] for r in records}),
                unique_hourly_vessel_berth_records=len(records),catalogue=info,raw_iw_with_local_polygon=len(actual),
                prelaunch_control=zero_info,clock_trials=utc_trials,raw_anonymous_requests=access,
                added_formal_scored_area_km2=0)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(),ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")

