"""Query only the official Finnish read-only AIS interface and public ASF metadata."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import requests
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
GROUPS=(22,25,31)
FIN_SPEC="https://meri.digitraffic.fi/swagger/openapi.json"
FIN_POINTS="https://meri.digitraffic.fi/api/ais/v1/locations"
ASF="https://cmr.earthdata.nasa.gov/search/granules.json"
ASF_PARAMS={"collection_concept_id":"C2709161906-ASF",
            "temporal":"2025-07-24T04:59:50Z,2025-07-24T05:00:36Z",
            "page_size":150,"bounding_box":"14,53,22,57"}
MIN_UTC="2025-07-24T04:57:00+00:00"
MAX_UTC="2025-07-24T05:03:40+00:00"
CAP=4*1024**2
FIN_META_LIMIT=128*1024
ASF_LIMIT=540*1024
POINTS_LIMIT=512*1024
HEAD={"Accept-Encoding":"identity","Digitraffic-User":"Anonymous civil dataset scope verification/1.0"}


def get(url,limit,params=None,accept_encoding="identity"):
    try:
        with requests.Session() as s:
            s.trust_env=False
            with s.get(url,params=params,headers={**HEAD,"Accept-Encoding":accept_encoding},stream=True,timeout=(5,12),allow_redirects=False) as r:
                reported=r.headers.get("Content-Length")
                if reported and int(reported)>limit:
                    return None,dict(http=r.status_code,transport="reported_body_exceeds_bound",received=0,reported=int(reported))
                body=r.raw.read(limit+1)
                status=r.status_code
                content_encoding=r.headers.get("Content-Encoding","identity")
        if len(body)>limit:
            return None,dict(http=status,transport="prefix_only_due_to_cap",received=len(body))
        summary=dict(http=status,received=len(body),transport="complete_bounded_body",
                     body_sha256=sha256(body).hexdigest(),content_encoding=content_encoding,
                     accept_encoding=accept_encoding)
        try:
            if content_encoding=="gzip":
                with GzipFile(fileobj=BytesIO(body)) as compressed:
                    body=compressed.read(limit+1)
                if len(body)>limit:
                    return None,{**summary,"transport":"decoded_body_exceeds_bound"}
            return json.loads(body),summary
        except (UnicodeError,ValueError,EOFError,OSError):
            return None,{**summary,"transport":"not_valid_JSON"}
    except (OSError,requests.RequestException) as e:
        return None,dict(transport=type(e).__name__,received=None)


def polygon(text):
    xy=list(map(float,text.split()))
    return Polygon([(xy[i+1],xy[i]) for i in range(0,len(xy),2)])


def geometry():
    prior=json.loads((PUBLIC/"baltic_rf_free_coverage/coverage.json").read_bytes())
    wanted={r["slc_burst"]:r for r in prior["groups"] if r["group"] in GROUPS}
    source,status=get(ASF,ASF_LIMIT,ASF_PARAMS)
    if source is None:
        return {},status
    nominal=json.loads((PUBLIC/"baltic_july_ais_alternatives/order_check.json").read_bytes())
    parent=Polygon(nominal["nominal_CMR"]["coordinates_lon_lat"])
    candidates={}
    for item in source.get("feed",{}).get("entry",[]):
        match=wanted.get(item["title"])
        if match is None:
            continue
        shape=unary_union([polygon(p) for group in item["polygons"] for p in group])
        art=match["slc_bounds_wsen"]
        if any(abs(a-b)>1e-6 for a,b in zip(shape.bounds,art,strict=True)):
            raise ValueError("Full public polygon bounds disagree with recorded burst")
        a,b=(datetime.fromisoformat(match[k]) for k in ("first_utc","last_utc"))
        if not shape.is_valid or shape.is_empty:
            raise ValueError("ASF returned an invalid declared group polygon")
        candidates[match["group"]]=(shape,a,b,dict(
            title=item["title"],full_polygon=True,bbox_wsen=art,
            nominal_parent_covers_group_polygon=parent.covers(shape),
            parent_intersection_fraction_in_degree_plane=shape.intersection(parent).area/shape.area,
            radar_first_utc=a.isoformat(),radar_last_utc=b.isoformat()))
    if set(candidates)!=set(GROUPS):
        raise ValueError("Missing one of the three previously selected ASF full polygons")
    return candidates,status


def iso_from_ms(value):
    return datetime.fromtimestamp(value/1000,tz=timezone.utc)


def summarize(doc,receipt,groups,begin,end):
    if isinstance(doc,dict) and isinstance(doc.get("features"),list):
        seen=0
        valid_times=[]
        inside=0
        count={key:{"direct":0,"within_30s":0,"within_60s":0,"within_180s":0}
               for key in groups}
        for row in doc["features"]:
            epoch=row.get("properties",{}).get("timestampExternal")
            coords=(row.get("geometry") or {}).get("coordinates")
            if not isinstance(epoch,(int,float)) or not coords or len(coords)<2:
                continue
            t=iso_from_ms(epoch)
            valid_times.append(epoch)
            if begin<=t<=end:
                inside+=1
            seen+=1
            for key,(shape,a,b,_) in groups.items():
                if not shape.covers(Point(*coords[:2])):
                    continue
                mid=a+(b-a)/2
                count[key]["direct"]+=int(a<=t<=b)
                for radius in (30,60,180):
                    count[key][f"within_{radius}s"]+=int(abs((t-mid).total_seconds())<=radius)
        return dict(**receipt,kind=doc.get("type"),feature_rows=len(doc["features"]),
                    coordinate_and_external_timestamp_rows=seen,returned_rows_in_requested_time=inside,
                    returned_time_min_utc=iso_from_ms(min(valid_times)).isoformat() if valid_times else None,
                    returned_time_max_utc=iso_from_ms(max(valid_times)).isoformat() if valid_times else None,
                    exact_group_polygon_window_row_counts=count)
    return dict(**receipt,kind="missing_valid_FeatureCollection",explicit_target_support=None)


def queries(accept_encoding):
    assert FIN_META_LIMIT+ASF_LIMIT+4*(POINTS_LIMIT+1)<CAP
    groups,exchange=geometry()
    docs,meta=get(FIN_SPEC,FIN_META_LIMIT)
    operation=docs["paths"]["/api/ais/v1/locations"]["get"] if docs else {}
    approved={x["name"]:x.get("description","") for x in operation.get("parameters",[])}
    if not {"from","to","radius","latitude","longitude"}<=approved.keys():
        raise ValueError("Official documentation did not confirm the bounded request fields")
    a,b=map(datetime.fromisoformat,(MIN_UTC,MAX_UTC))
    now=datetime.now(timezone.utc)
    scenarios={
        "historic_selected_group_area":(a,b,55.25,17.86,75,groups),
        "historic_helsinki_control":(a,b,60.13,24.94,45,{}),
        "recent_helsinki_control":(now-timedelta(hours=1),now+timedelta(minutes=1),60.13,24.94,45,{}),
        "recent_selected_group_area_control":(now-timedelta(hours=1),now+timedelta(minutes=1),55.25,17.86,75,{})
    }
    def run(spec):
        name,(start,stop,lat,lon,radius,shapes)=spec
        params={"from":int(start.timestamp()*1000),"to":int(stop.timestamp()*1000),
                "latitude":lat,"longitude":lon,"radius":radius}
        rows,receipt=get(FIN_POINTS,POINTS_LIMIT,params,accept_encoding)
        return name,dict(query=params,from_utc=start.isoformat(),to_utc=stop.isoformat(),
                         **summarize(rows,receipt,shapes,start,stop))
    with ThreadPoolExecutor(4) as pool:
        output=dict(pool.map(run,scenarios.items()))
    return dict(status="executed",points=output,full_group_geometry={k:v[3] for k,v in groups.items()},
                source_metadata=dict(asf=exchange,fintraffic=meta,operation_summary=operation.get("summary"),
                                     allowed_parameters=approved),
                max_response_body_budget_bytes=CAP,official_ais_records_saved=0,
                radar_science_bytes=0,formal_confirmation_scored=False)


if __name__=="__main__":
    q=ArgumentParser(description=__doc__)
    q.add_argument("--output",type=Path,default=HERE/"result.json")
    q.add_argument("--accept-encoding",choices=("gzip","identity"),default="gzip")
    a=q.parse_args()
    evidence=queries(a.accept_encoding)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(evidence,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(evidence,allow_nan=False),flush=True)

