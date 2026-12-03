"""Verify public Norwegian AIS access, and locate exact RFInject/ASF metadata."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import requests
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
ASC = "https://cmr.earthdata.nasa.gov/search/granules.json"
API = "https://kystdatahuset.kystverket.no/ws/api/ais/positions/within-bbox-time"
SPEC = "https://kystdatahuset.kystverket.no/ws/swagger/v1/swagger.json"
SOURCE = "s1b-iw-raw-s-vh-20210730t163839-20210730t163912-028026-0357e5.zarr"
PARENT = "S1B_IW_RAW__0SDV_20210730T163839_20210730T163912_028026_0357E5_D14F"
BUCKET = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/" + SOURCE
WATER = "9,63,16.5,66"
FIRST = datetime.fromisoformat("2021-07-30T16:38:39+00:00")
LAST = datetime.fromisoformat("2021-07-30T16:39:12+00:00")


def request(method, url, limit, **kwargs):
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.request(method, url, allow_redirects=False, stream=True,
                                 timeout=(8, 12), headers={"Accept-Encoding":"identity"}, **kwargs) as res:
                if int(res.headers.get("Content-Length", "0")) > limit:
                    return None, {"http":res.status_code,"received":0,"transport":"declared_size_exceeds_cap"}
                body = res.raw.read(limit + 1)
                receipt = {"http":res.status_code,"received":len(body),"transport":"complete_bounded_body"}
                if len(body)>limit:
                    return None, {**receipt,"transport":"cap_exceeded"}
                receipt["body_sha256"] = sha256(body).hexdigest()
                note = res.headers.get("X-Migration-Notes")
                if note:
                    receipt["migration_note_header"] = note
        try:
            return json.loads(body),receipt
        except (UnicodeError, ValueError):
            return None,{**receipt,"transport":"not_json"}
    except (OSError, requests.RequestException) as e:
        return None, {"received":0,"transport":type(e).__name__}


def get_geometry():
    p={"collection_concept_id":"C2709161906-ASF","temporal":"2021-07-30T16:38:39Z,2021-07-30T16:39:12Z",
       "page_size":150,"bounding_box":WATER}
    data, summary=request("GET",ASC,310*1024,params=p)
    out={}
    for row in (data or {}).get("feed",{}).get("entry",[]):
        if "-BURST" not in row["title"] or "_VH_" not in row["title"]:
            continue
        def poly(text):
            latlon=list(map(float,text.split()))
            return Polygon([(latlon[i+1],latlon[i]) for i in range(0,len(latlon),2)])
        geo=unary_union([poly(ring) for collection in row["polygons"] for ring in collection])
        if geo.is_empty or not geo.is_valid:
            continue
        out[row["title"]] = (geo,row)
    return out,summary


def bucket(url):
    data, summary=request("GET",url,32*1024,params={"limit":100})
    if not isinstance(data,list):
        return summary
    names=[str(row.get("path","")).rsplit("/",1)[-1] for row in data]
    return {**summary,"zarr_group_count":sum(bool(re.fullmatch(r"burst_[0-9]+",n)) for n in names),
            "has_root_zarr_metadata":"zarr.json" in names,"has_echo_array":"echo" in names,
            "has_chunk_count":sum(n.isdigit() for n in names)}


def points(parameters, polygons=None):
    data, summary=request("POST",API,130*1024,json=parameters)
    result={**summary,"input":parameters,"success":None,"data_rows":None}
    if not isinstance(data,dict):
        return result
    result["success"]=data.get("success")
    message=data.get("msg")
    if isinstance(message,str):
        result["status_message"]=message
    rows=data.get("data")
    if result["success"] is not True or not isinstance(rows,list):
        return result
    polygon_rows={key:dict(direct=0,within_30s=0,within_60s=0,within_180s=0) for key in polygons or {}}
    result["data_rows"]=len(rows)
    stamps=[]
    unparsed=0
    start,stop=(datetime.strptime(parameters[k],"%Y%m%d%H%M").replace(tzinfo=timezone.utc) for k in ("start","end"))
    valid_window_rows=0
    for row in rows:
        try:
            now=datetime.fromisoformat(row[1].replace("Z","+00:00"))
            now=now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
            point=Point(float(row[2]),float(row[3]))
        except (TypeError,ValueError,IndexError):
            unparsed+=1
            continue
        stamps.append(now)
        valid_window_rows+=int(start<=now<=stop)
        for name,(shape, metadata) in (polygons or {}).items():
            if not shape.covers(point):
                continue
            a=datetime.fromisoformat(metadata["time_start"].replace("Z","+00:00"))
            b=datetime.fromisoformat(metadata["time_end"].replace("Z","+00:00"))
            delta=abs((now-(a+(b-a)/2)).total_seconds())
            polygon_rows[name]["direct"]+=int(a<=now<=b)
            for seconds in (30,60,180):
                polygon_rows[name][f"within_{seconds}s"]+=int(delta<=seconds)
    result.update(valid_window_rows=valid_window_rows,unparsed_rows=unparsed,
                  time_min_utc=min(stamps).isoformat() if stamps else None,
                  time_max_utc=max(stamps).isoformat() if stamps else None,
                  asf_polygon_aggregates=polygon_rows)
    return result


def lookup():
    # Read-only POST is the documented synchronous query method, not the HAIS order form.
    target=dict(bbox=WATER,start="202107301635",end="202107301643",minSpeed=-1)
    same_area=dict(bbox=WATER,start="202612031330",end="202612031333",minSpeed=-1)
    control=dict(bbox="10.60,59.80,10.77,59.92",start="202611291200",end="202611291203",minSpeed=-1)
    example=dict(bbox="5.28682157,59.78800673,5.33535137,59.83483231",
                 start="202601011000",end="202601011015",minSpeed=-1)
    with ThreadPoolExecutor(7) as jobs:
        look=jobs.submit(get_geometry)
        doc=jobs.submit(request,"GET",SPEC,610*1024)
        primary=jobs.submit(bucket,BUCKET)
        areas=jobs.submit(bucket,BUCKET+"/burst_0")
        stems=jobs.submit(bucket,BUCKET+"/burst_0/echo/c")
        now=jobs.submit(points,same_area)
        current=jobs.submit(points,control)
        documented=jobs.submit(points,example)
        geo,geometry=look.result()
        then=jobs.submit(points,target,geo)
        spec,spec_receipt=doc.result()
        detail=(spec or {}).get("paths",{}).get("/api/ais/positions/within-bbox-time",{}).get("post",{})
        output=dict(source=SOURCE,source_parent=PARENT,source_utc=[FIRST.isoformat(),LAST.isoformat()],
                    source_bucket=primary.result(),source_bucket_burst_0=areas.result(),
                    source_bucket_burst_0_echo_chunks=stems.result(),asf_burst_request=geometry,
                    available_asf_vh_bursts={key:dict(utc_a=row["time_start"],utc_b=row["time_end"],bounds=shape.bounds)
                                           for key,(shape,row) in geo.items()},
                    nca_openapi=dict(spec_receipt,operational_notes=detail.get("description")),
                    historic_candidate=then.result(),same_area_2026=now.result(),
                    recent_oslo_control=current.result(),official_example_area_2026=documented.result(),
                    individual_positions_saved=0,radar_payload_bytes=0,formal_scoring=False)
    return output


if __name__=="__main__":
    output=lookup()
    with (HERE/"norway_candidate.json").open("x", encoding="utf-8") as stream:
        json.dump(output,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")
    print(json.dumps({key:val for key,val in output.items() if key!="available_asf_vh_bursts"}),flush=True)
