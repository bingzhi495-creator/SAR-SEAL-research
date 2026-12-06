"""Bounded anonymous check of EVHOE field observations against Sentinel-1A 82C1."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
from urllib.parse import urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup
from pyproj import CRS, Transformer
import requests
from shapely.geometry import LineString, Point
from shapely.ops import transform
from urllib3.exceptions import HTTPError

HOST = "https://campagnes.flotteoceanographique.fr/"
DAY = date(2020,12,3)
ICES = "https://datras.ices.dk/webservices/DATRASWebService.asmx/getHHdata"
OBIS = "https://api.obis.org/v3/occurrence"
OBIS_ID = "924c4d25-6358-44a3-8f4d-24086256ad3e"


def fetch(url, query, maximum, byte_range=None):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    for attempt in range(3):
        try:
            with requests.get(url, params=query, headers=headers, auth=lambda req:req,
                              timeout=(6,11), stream=True) as response:
                body = response.raw.read(maximum+1, decode_content=True)
                receipt = dict(url=url, query=query, requested_range=byte_range, http=response.status_code,
                               mime=response.headers.get("Content-Type"), content_range=response.headers.get("Content-Range"),
                               bytes=len(body), max_bytes=maximum, sha256=sha256(body).hexdigest(),
                               final_host=urlsplit(response.url).hostname)
            if len(body)>maximum:
                raise ValueError("Metadata response exceeds cap")
            if receipt["http"] not in {502,503,504} or attempt == 2:
                return body, receipt
        except (requests.RequestException, HTTPError, OSError):
            if attempt == 2:
                raise


def min_time(lo, hi, a, b):
    return max(0, (lo-b).total_seconds(), (a-hi).total_seconds())


def scope_ices(body, start, end, parent):
    obj = ElementTree.fromstring(body)
    valid = []
    for row in obj:
        data = {item.tag.rsplit("}",1)[-1]:item.text for item in row}
        digits = str(data["TimeShot"]).strip().zfill(4)
        hour, minute = int(digits[:2]), int(digits[2:])
        try:
            begun = datetime(*(int(data[key]) for key in ("Year","Month","Day")),hour,minute,tzinfo=timezone.utc)
            duration = int(data["HaulDur"])
            if not 0 < duration < 180:
                continue
            coords = [(float(data[a]),float(data[b])) for a,b in (("ShootLong","ShootLat"),("HaulLong","HaulLat"))]
            if not all(-180<=lon<=180 and -90<=lat<=90 for lon,lat in coords):
                continue
        except (TypeError, ValueError):
            continue
        ended = begun + timedelta(minutes=duration)
        line = LineString(coords)
        within = [parent.covers(Point(v)) for v in coords]
        gap = min_time(begun,ended,start,end)
        valid.append((begun, ended, gap, within, parent.intersects(line)))
    day_rows = [r for r in valid if r[0].date()==DAY]
    exact = [r for r in valid if r[2]==0]
    lead = [r for r in valid if r[2]<=59]
    return dict(raw_rows=len(obj), valid_rows=len(valid), target_day_rows=len(day_rows),
                exact_time_rows=len(exact), rows_with_59_second_rounding=len(lead),
                any_vessel_endpoint_or_chord_intersection_rows=sum(r[4] for r in valid),
                same_day_vessel_endpoint_or_chord_intersection_rows=sum(r[4] for r in day_rows),
                joint_59s_time_and_geometry_rows=sum(r[4] for r in lead),
                nearest_day_haul_range_s=min(r[2] for r in day_rows),
                nearest_haul_any_day_with_spatial_intersection_s=min((r[2] for r in valid if r[4]), default=None))


def scope_track(raw, fid, parent):
    payload = json.loads(raw)
    feat = payload["html"]
    if feat["fileid"] != fid or feat["campaignid"] != 18000661:
        raise ValueError("Mismatched Ifremer file record")
    vertices = feat["map"]["data"]["travel"]
    keys = {k for item in vertices for k in item}
    coords = [(item["longitude"],item["latitude"]) for item in vertices]
    local = CRS.from_proj4("+proj=aeqd +ellps=WGS84 +lon_0=-5 +lat_0=51")
    project = Transformer.from_crs(4326, local, always_xy=True).transform
    line = LineString(coords)
    desc = BeautifulSoup(feat["desc"],"html.parser")
    rows = {row.th.get_text(" ",strip=True):row.td.get_text(" ",strip=True) for row in desc.select("tr") if row.th and row.td}
    return dict(name=feat["file_name"], begins_as_published=rows["Begin date"], ends_as_published=rows["End date"],
                volume=rows["Volume"], fields=sorted(keys), vertices=len(coords),
                vertices_in_parent=sum(parent.covers(Point(x)) for x in coords),
                chord_geometry_intersects_nominal_parent=parent.intersects(line),
                nearest_chord_to_nominal_parent_km=round(transform(project,parent).distance(transform(project,line))/1000,6),
                public_track_vertex_times=any("time" in x.lower() or "date" in x.lower() for x in keys))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("continuation",type=Path)
    p.add_argument("catalogue",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    helpers=runpy.run_path(str(args.continuation/"sarfish_holdout_honduras_reference"/"probe.py"))
    parents=helpers["registry"](args.catalogue)
    key, = [s for s in parents if s.removesuffix(".SAFE").endswith("_82C1")]
    parent=parents[key]
    _, t0,t1=helpers["parse"](key)
    start,end=map(helpers["utc"],(t0,t1))
    cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
    cmr_query = {"concept_id":"G1974046750-ASF"}
    obis_query={"datasetid":OBIS_ID,"startdate":"2020-12-03","enddate":"2020-12-04","size":20}
    control_query={**obis_query,"startdate":"2020-01-01","enddate":"2021-01-01"}
    jobs={
        "official_parent":(cmr_url,cmr_query,85_000),
        "public_data_basket":("https://donnees-campagnes.flotteoceanographique.fr/panier",None,75_000),
        "ices_evhoe":(ICES,{"survey":"EVHOE","year":2020,"quarter":4},550_000),
        "cruise":(HOST+"campagnes/18000661/",None,180_000),
        "nvi":(HOST+"getfile",{"id":"303560_1","campaign":""},100_000),
        "met":(HOST+"getfile",{"id":"303568_1","campaign":""},100_000),
        "nvi_file_gate":(HOST+"file",{"id":"303560_1"},35_000,"bytes=0-8191"),
        "obis_day":(OBIS,obis_query,65_000),
        "obis_control_2020":(OBIS,control_query,135_000),
    }
    with ThreadPoolExecutor(max_workers=7) as service:
        future={key:service.submit(fetch,*query) for key,query in jobs.items()}
        read={key:job.result() for key,job in future.items()}
    if any(x[1]["http"]!=200 for k,x in read.items() if k!="nvi_file_gate"):
        raise ValueError("Unexpected source HTTP status")
    cruise=BeautifulSoup(read["cruise"][0],"html.parser")
    links = [x.get("href","") for x in cruise.select("a[href]")]
    if not any(x.endswith("303560_1") for x in links) or not any(x.endswith("303568_1") for x in links):
        raise ValueError("Cruise page changed candidate links")
    raw_meta, = json.loads(read["official_parent"][0])["items"]
    extent = raw_meta["umm"]["TemporalExtent"]["RangeDateTime"]
    root_time = [datetime.fromisoformat(extent[k].replace("Z","+00:00")) for k in ("BeginningDateTime","EndingDateTime")]
    if max(abs((actual - previous).total_seconds()) for actual, previous in zip(root_time,(start,end)))>=1:
        raise ValueError("Published product clocks disagree")
    start,end=root_time
    basket=BeautifulSoup(read["public_data_basket"][0],"html.parser")
    public_form=basket.select_one("#submitform").find_parent("form")
    basket_steps={"method":public_form["method"],"form":public_form["action"],"submitted":False}
    gate_body, gate_receipt = read["nvi_file_gate"]
    nvi_gate = dict(http=gate_receipt["http"], html_wrapper=bool("text/html" in gate_receipt["mime"] and b"<!DOCTYPE" in gate_body))
    ices = scope_ices(read["ices_evhoe"][0],start,end,parent)
    obis = {}
    for name in ("obis_day","obis_control_2020"):
        value=json.loads(read[name][0])
        obis[name] = dict(result_records_returned=len(value["results"]), advertised_total=value.get("total"))
    detail=dict(
        date="2020-12-03", mode="civil independent vessel GPS catalogue and fishing effort admission",
        parent_product=key, parent_catalogue=145, parent_time_utc=[x.isoformat() for x in (start,end)],
        tables={k:scope_track(read[k][0],fid,parent) for k,fid in (("nvi","303560_1"),("met","303568_1"))},
        public_nvi_file_direct_http_response=nvi_gate, public_data_basket=basket_steps, ices=ices, obis=obis,
        navigation_payload_points_read=0, radar_waveform_bytes_read=0,
        independent_complete_scene_labels=0, admitted_positive_ship_pairs=0,
        receipts={key:val[1] for key,val in read.items()},
    )
    args.out.write_text(json.dumps(detail,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
