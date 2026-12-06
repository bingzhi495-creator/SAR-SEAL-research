"""Measure anonymous historic AIS and anchorage coverage for two public Sentinel-1 passes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import requests
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union
from shapely.validation import make_valid


HERE=Path(__file__).resolve().parent
ORIG=HERE.parent
KYST="https://kystdatahuset.kystverket.no/ws"
AIS=KYST+"/api/ais/positions/within-bbox-time"
ANCHOR=KYST+"/api/anchorage/"
CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
GEOREF={
    "D14F": ("G2097271738-ASF","S1B_IW_RAW__0SDV_20210730T163839_20210730T163912_028026_0357E5_D14F",
             "2021-07-30T16:38:39.645607Z","2021-07-30T16:39:12.045036Z"),
    "2BCB": ("G1618034231-ASF","S1A_IW_RAW__0SDV_20190610T052901_20190610T052933_027613_031DC6_2BCB",
             "2019-06-10T05:29:01Z","2019-06-10T05:29:33Z")}
CONTROL=box(4.92,59.6,5.45,60.)
U=timezone.utc
DTFMT="%Y%m%d%H%M"


def utc(s):
    t=datetime.fromisoformat(s.replace("Z","+00:00"))
    return t.astimezone(U) if t.tzinfo else t.replace(tzinfo=U)


def pull(url,cap,*,q=None,args=None,prefer_direct=False):
    modes=(False,True) if prefer_direct else (True,False)
    for env in modes:
        try:
            with requests.Session() as sess:
                sess.trust_env=env
                sess.auth=lambda request:request
                with sess.request("GET" if args is None else "POST",url,params=q,json=args,
                            timeout=(6,17),headers={"Accept-Encoding":"identity"},allow_redirects=False,stream=True) as r:
                    data=r.raw.read(cap+1,decode_content=True)
                    rec=dict(url=url,http=r.status_code,body_bytes=len(data),sha256=sha256(data).hexdigest(),
                             migration_header_present="X-Migration-Notes" in r.headers,
                             cap_bytes=cap)
                    if len(data)>cap:
                        return None,rec|{"terminal":"body_cap_exceeded"}
                    try:
                        obj=json.loads(data)
                    except ValueError:
                        obj=None
                    return obj,rec|{"terminal":"response"}
        except requests.RequestException:
            continue
    return None,dict(url=url,http=None,body_bytes=0,terminal="requests_timeout_or_transport_failure")


def exact_concept(k):
    concept,name,a,b=GEOREF[k]
    j,rec=pull(CMR,60_000,q={"concept_id":concept,"page_size":1})
    row,=j["feed"]["entry"]
    if row["id"]!=concept or row["producer_granule_id"].removesuffix(".SAFE")!=name:
        raise ValueError("Official radar CMR product differs")
    p=unary_union([make_valid(Polygon(np.fromstring(s,sep=" ").reshape(-1,2)[:,::-1]))
                   for g in row["polygons"] for s in g])
    return (p,utc(a),utc(b)),rec|{"concept":concept,"product":name,
                                 "directory_start":row["time_start"],"directory_end":row["time_end"]}


def positions(region,a,b,margin):
    step=lambda t:t.replace(second=0,microsecond=0)
    start=(a-timedelta(seconds=margin))
    stop=b+timedelta(seconds=margin)
    mins=(step(start),step(stop)+timedelta(minutes=1))
    bb=region.bounds
    edge=[math.floor(x*1e6)/1e6 for x in bb[:2]]+[math.ceil(x*1e6)/1e6 for x in bb[2:]]
    args=dict(bbox=",".join(f"{v:.6f}" for v in edge),start=mins[0].strftime(DTFMT),end=mins[1].strftime(DTFMT),
              minSpeed=0)
    d,r=pull(AIS,1_200_000,args=args,prefer_direct=True)
    out=r|{"requested_minute_UTC":[t.isoformat() for t in mins],
           "scientific_interval_UTC":[start.isoformat(),stop.isoformat()],
           "geometry_scope":"public acquire footprint or fixed control rectangle"}
    if r.get("http")!=200 or not isinstance(d,dict) or d.get("success") is not True:
        return out|{"success":False,"returned_records":None}
    rows=d["data"]
    covered=[]
    exact=[]
    overlap=[]
    for key,stamp,x,y,*_ in rows:
        if region.covers(Point(x,y)):
            q=utc(stamp)
            covered.append((key,q))
            if start<=q<=stop:
                overlap.append((key,q))
            if a<=q<=b:
                exact.append((key,q))
    return out|dict(success=True,returned_records=len(rows),returned_keys=len({x[0] for x in rows}),
        spatial_records=len(covered),spatial_keys=len({x[0] for x in covered}),
        expanded_exact_UTC_records=len(overlap),expanded_exact_UTC_keys=len({x[0] for x in overlap}),
        raw_acquisition_interval_records=len(exact),raw_acquisition_interval_keys=len({x[0] for x in exact}),
        returned_position_schema_min_columns=min(map(len,rows),default=0))


def transport_counts(d):
    return {"field_keys":sorted(d) if isinstance(d,dict) else None,"sequence_record_count":len(d) if isinstance(d,list) else None}


def summarize_stays(entries,a,b):
    rows=entries
    if isinstance(rows,dict):
        found={k:len(v) for k,v in rows.items() if isinstance(v,list)}
        if len(found)==1:
            rows=next(v for v in rows.values() if isinstance(v,list))
        else:
            return transport_counts(rows)|{"official_records":None,"schema_list_member_counts":found}
    if not isinstance(rows,list):
        return transport_counts(rows)|{"official_records":None}
    row_keys=sorted(set().union(*(r.keys() for r in rows if isinstance(r,dict))))
    columns=defaultdict(list)
    groups=[]
    parsed=0
    for r in rows:
        if not isinstance(r,dict):
            continue
        normalized={k.lower().replace("_",""):v for k,v in r.items()}
        begin=next((v for k,v in normalized.items() if ("start" in k or "arrival" in k) and isinstance(v,str)),None)
        finish=next((v for k,v in normalized.items() if ("end" in k or "depart" in k) and isinstance(v,str)),None)
        for k,v in normalized.items():
            if isinstance(v,str) and len(v)>10 and v[:4].isdigit() and ("time" in k or "arriv" in k or "start" in k):
                columns[k].append(v)
        if begin and finish:
            try:
                p,q=utc(begin),utc(finish)
                parsed+=1
                if p<=b and q>=a:
                    groups.append(1)
            except ValueError:
                pass
    loc=[k for k in row_keys if k.lower() in ("latitude","lat","lon","lng","longitude","position","point","coordinates")]
    return dict(official_records=len(rows),returned_record_fields=row_keys,position_fields=loc,
                genuine_overlap_status="raw interval compared for parseable records",
                interpretable_stay_intervals=parsed,intersects_radar_clock=len(groups),
                returned_time_candidate_fields=sorted(columns))


def anchor_check(shapes):
    root,audit=pull(ANCHOR+"areas",150_000)
    items=root["data"]
    ids={x["id"] for x in items}
    geo,g=pull(ANCHOR+"area/geojson",1_400_000,args={"anchorageSysIds":sorted(ids)})
    if not isinstance(geo,dict) or geo.get("success") is not True:
        return dict(areas=audit,official_area_count=len(ids),official_geometry=g,confirmed_claim=False)
    features=geo["data"]
    index={f["id"]:make_valid(shape(f["geometry"])) for f in features if f.get("geometry")}
    if len(index)!=len(ids) or set(index)!=ids:
        raise ValueError("Authority list and anchorage geometry IDs did not reproduce")
    by={}
    fixed={k:sorted(i for i,m in index.items() if m.intersects(obj[0])) for k,obj in shapes.items()}
    anchor_lock=dict(protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
       area_list_count=len(ids),official_geometry_count=len(index),
       candidate_counts={k:len(v) for k,v in fixed.items()},
       candidate_ids_sha256={k:sha256(json.dumps(v).encode()).hexdigest() for k,v in fixed.items()})
    (HERE/"anchor_prelock.json").write_text(json.dumps(anchor_lock,indent=2,sort_keys=True)+"\n",encoding="utf8")
    for k,(geo,a,b) in shapes.items():
        lo=a-timedelta(minutes=5)
        hi=b+timedelta(minutes=5)
        req={"anchorageSysIds":fixed[k],"startTime":lo.isoformat(),"endTime":hi.isoformat()}
        d,r=pull(ANCHOR+"anchorage/for-sysid-time",500_000,args=req)
        ok=r["http"]==200 and isinstance(d,dict) and d.get("success") is True
        by[k]=r|dict(official_aligned_zones=len(fixed[k]),start_UTC=lo.isoformat(),stop_UTC=hi.isoformat(),
                     success=ok,detail=summarize_stays(d.get("data"),a,b) if ok else None)
    return dict(areas=audit,official_geometry=g,official_area_count=len(ids),official_geometry_count=len(index),
                visit_response=by)


def main():
    contract,cr=pull(KYST+"/swagger/v1/swagger.json",800_000)
    desc=contract["paths"]["/api/ais/positions/within-bbox-time"]["post"]["description"]
    options={"documentation":cr,"mentions_track_vertices": "vertices" in desc,
             "warns_2026_11_migration": "2026-11" in desc,
             "mentions_temporary_2026_archive_limit":"Temporarily, only data from 2026-01-01" in desc,
             "mentions_preexisting_data_from_2016":"2016-01-01" in desc,
             "mentions_at_most_one_position_per_30_seconds":"one position per 30 seconds" in desc}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs={k:pool.submit(exact_concept,k) for k in GEOREF}
        shapes={}; rad={}
        for k,f in jobs.items():
            shapes[k],rad[k]=f.result()
        queries={k:pool.submit(positions,*v,180) for k,v in shapes.items()}
        for k,(p,a,b) in shapes.items():
            queries[k+"_same_geometry_2024"]=pool.submit(positions,p,a.replace(year=2024),b.replace(year=2024),180)
        for year in range(2019,2026):
            queries["same_West_control_"+str(year)]=pool.submit(positions,CONTROL,
                datetime(year,3,11,15,41,tzinfo=U),datetime(year,3,11,15,45,59,tzinfo=U),0)
        q=pool.submit(anchor_check,shapes)
        ais={k:f.result() for k,f in queries.items()}
        ancillary=q.result()
    output=dict(experiment_protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
      official_API_contract=options,exact_public_radar_bindings=rad,bounded_position_checks=ais,
      separate_anchorage_event_scope=ancillary,access_to_alternate_HAIS_email_archive_unattempted=True,
      no_individual_Vessel_track_or_QA_measurements_persisted=True,actual_population_denominator_unknown=True)
    (HERE/"receipt.json").write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    for k,v in ais.items():
        print(k,v["http"],v["returned_records"],v.get("expanded_exact_UTC_keys"),flush=True)
    print("Anchorage",ancillary.get("official_geometry_count"),ancillary.get("visit_response"),flush=True)


if __name__=="__main__":
    main()
