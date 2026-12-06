"""Join bounded NOAA PMEL instrument-position samples to the RFInject 8693 pass."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from csv import DictReader
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
from math import asin, cos, isfinite, radians, sin, sqrt
from pathlib import Path
import re

import requests
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points


NOAA = "https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0315137/MLYD20231119.csv"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
START = datetime(2023,11,20,11,46)
STOP = datetime(2023,11,20,11,46,33)
RAW = "S1A_IW_RAW__0SDV_20231120T114600_20231120T114633_051300_063088_8693"


def bounded_public_read(url, limit, *, params=None, start=None):
    headers = {"Accept-Encoding":"identity"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start+limit-1}"
    for use_proxy in (True,False,True):
        with requests.Session() as session:
            session.trust_env = use_proxy
            session.auth = lambda request:request
            try:
                with session.get(url, params=params, headers=headers, timeout=(7,17),
                                 stream=True,allow_redirects=False) as response:
                    expected_status = 200 if start is None else 206
                    if response.status_code!=expected_status:
                        raise ValueError(f"Publisher returned HTTP {response.status_code} for {url}")
                    body=response.raw.read(limit+1, decode_content=True)
                    content_range=response.headers.get("Content-Range")
                    if len(body)>limit or (start is not None and (len(body)!=limit or not re.fullmatch(
                            f"bytes {start}-{start+limit-1}/[0-9]+", content_range or ""))):
                        raise ValueError("Read did not match the specified public bound")
                    return body, {"publisher_url":url,"status":response.status_code,"bytes":len(body),
                                  "sha256":sha256(body).hexdigest(),"content_range":content_range,
                                  "etag":response.headers.get("ETag"),"cmr_hits":response.headers.get("CMR-Hits")}
            except requests.RequestException as error:
                fail=type(error).__name__
    raise ConnectionError(f"{fail} for the public endpoint {url}") from None


def position_samples():
    header, first = bounded_public_read(NOAA,2048,start=0)
    span,last = bounded_public_read(NOAA,9100,start=44900)
    if not first["etag"] or first["etag"] != last["etag"]:
        raise ValueError("Published CSV changed between bounded reads.")
    columns = header.decode().splitlines()[4]
    lines=span.decode().splitlines()[1:-1]
    data=[]
    for row in DictReader(StringIO(columns+"\n"+"\n".join(lines))):
        when=datetime.strptime(row["DATE_UTC__ddmmyyyy"]+" "+row["TIME_UTC_hh:mm:ss"],"%d%m%Y %H:%M:%S")
        lat,lon=float(row["LAT_dec_degree"]), float(row["LONG_dec_degree"])
        if not (-90<=lat<=90 and -180<=lon<=180 and isfinite(lat) and isfinite(lon)):
            raise ValueError("Invalid geographic fields in public science CSV")
        data.append((when,Point(lon,lat)))
    times=[when for when,_ in data]
    if times!=sorted(set(times)) or not times[0]<START-timedelta(minutes=5)<STOP+timedelta(minutes=5)<times[-1]:
        raise ValueError("Exact retrieved byte bracket should cover both the pass and adjacent controls.")
    return data, [first,last]


def rectangle(official_geometry, inventory):
    for file in sorted(inventory.glob("cmr[0-9]*.json")):
        body=file.read_bytes()
        record=json.loads(body).get(RAW)
        if record:
            if record["product"]!=RAW:
                raise ValueError("Wrong persisted official geometry record.")
            shape=Polygon(record["points"][0])
            if not shape.is_valid or shape.is_empty:
                raise ValueError("Mother polygon is invalid.")
            if shape.intersection(official_geometry).area / shape.union(official_geometry).area < .995:
                raise ValueError("Live official and stored ordinary RFInject footprints disagree.")
            return shape,{"ordinary_receipt_file":file.name,"sha256":sha256(body).hexdigest()}
    raise ValueError("No official footprint for the RFInject product.")


def arc_distance(first, second):
    low,high=map(radians,(first.y,second.y))
    dlon=radians(second.x-first.x)
    return 2*6371.009*asin(sqrt(sin((high-low)/2)**2+cos(low)*cos(high)*sin(dlon/2)**2))


def instant_offset(when):
    return max((START-when).total_seconds(),(when-STOP).total_seconds(),0)


def circumscribed(traces, shape):
    point_distances=[(instant_offset(t),arc_distance(p,nearest_points(p,shape)[1]),shape.covers(p)) for t,p in traces]
    return {str(seconds): {"valid_ship_gps_records":len(use),
                            "nominal_scene_contains":sum(hit for _,_,hit in use),
                            "closest_nominal_boundary_approx_km":min((d for _,d,_ in use),default=None)}
            for seconds in (0,60,180,300,900)
            if (use := [row for row in point_distances if row[0]<=seconds]) or seconds==0}


def official_mother():
    body, receipt = bounded_public_read(CMR,36000,params={"provider":"ASF","producer_granule_id":RAW,"page_size":6})
    raw, = [item for item in json.loads(body)["feed"]["entry"] if item["title"]==RAW+"-RAW"]
    lat_lon=[float(x) for x in raw["polygons"][0][0].split()]
    return Polygon(zip(lat_lon[1::2],lat_lon[::2])), receipt | {"official_granule_id":raw["id"]}


def reverse_search(same_instrument_position):
    test_windows = {
        "pass_plus_minus_180_s": (START-timedelta(seconds=180),STOP+timedelta(seconds=180)),
        "same_calendar_day": (datetime(2023,11,20),datetime(2023,11,20,23,59,59)),
        "neighbouring_days_positive_control": (datetime(2023,11,17),datetime(2023,11,24,23,59,59)),
    }
    results={}
    for name,(start,stop) in test_windows.items():
        utc_span=[t.isoformat()+"Z" for t in (start,stop)]
        body,receipt=bounded_public_read(CMR,100000,params={"provider":"ASF",
          "collection_concept_id[]":["C1214470561-ASF","C1327985647-ASF"],"temporal":",".join(utc_span),
          "point":f"{same_instrument_position.x},{same_instrument_position.y}","page_size":50})
        rows=json.loads(body)["feed"]["entry"]
        if len(rows)>=50:
            raise ValueError("Catalogue response exceeds one bounded page.")
        results[name]=receipt | {"query_utc_span":utc_span,"returned_catalogue_entries":len(rows),
                                 "matching_raw_science_slices":len([v for v in rows if v["title"].endswith("-RAW")])}
    return results


def main(inventory, output):
    with ThreadPoolExecutor(max_workers=2) as pool:
        positions=pool.submit(position_samples)
        official=pool.submit(official_mother)
        samples,noaa_reads=positions.result()
        official_polygon,nasa_receipt=official.result()
    shape,catalogue=rectangle(official_polygon, inventory)
    before=max((pair for pair in samples if pair[0]<START),key=lambda row:row[0])
    after=min((pair for pair in samples if pair[0]>STOP),key=lambda row:row[0])
    _, same_place = min(samples, key=lambda row:instant_offset(row[0]))
    output.write_text(json.dumps({"pass_RAW":RAW,"radar_name_UTC":[t.isoformat()+"Z" for t in (START,STOP)],
        "position_archive":"NOAA PMEL shipboard carbon observatory, NCEI accession 0315137",
        "publication_filesize_bytes":int(noaa_reads[0]["content_range"].split("/")[-1]),
        "partial_csv_reads":noaa_reads,"valid_positions_in_bounded_spanning_rows":len(samples),
        "before_start_nearest_position_gap_seconds":(START-before[0]).total_seconds(),
        "after_stop_nearest_position_gap_seconds":(after[0]-STOP).total_seconds(),
        "mother_geometry":catalogue | {"official_cmr_cross_check":nasa_receipt},
        "window_matches":circumscribed(samples,shape),
        "reverse_catalogue_near_closest_ship_position":reverse_search(same_place),
        "waveform_bytes_read":0,"new_civilian_reference_vessel_with_verified_overlap":0,
        "new_formal_rd_scored_area_km2":0},ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_rfinject_cmr_cache",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.ordinary_rfinject_cmr_cache,args.output)
