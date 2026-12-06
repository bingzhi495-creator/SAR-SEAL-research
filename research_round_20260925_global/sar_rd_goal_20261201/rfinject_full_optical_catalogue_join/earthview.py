"""Bounded local-zone timestamps from open 1 m EarthView catalogues."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy

import requests
import shapely
from shapely.geometry import box,shape


HERE=Path(__file__).resolve().parent
PATTERN=re.compile(rb'"href": "([^"]+/zone=(\d+[NS])/region=[^/]+/date=\d{4}-\d{2}-\d{2}/(\d{8}_\d{6})_[^"]+_metadata\.json)"')
ROOT="https://satellogic-earthview.s3.us-west-2.amazonaws.com/stac/"
ZONE_BUDGET=3_000_000
SAMPLE=4096
CAPS={"1360","ADC5","5B0E","E642","DD75"}
UTC_DELTA=180


def parse(text):
    return datetime.strptime(text,"%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)


def zones(foot,net_ocean):
    lo,la,hi,lb=foot.bounds
    names=set()
    for y0,y1,suffix in ((0,84,"N"),(-80,0,"S")):
        for zone in range(max(1,math.floor((lo+180)/6)+1),min(60,math.floor((hi+180)/6)+1)+1):
            rect=box(zone*6-186,y0,zone*6-180,y1)
            if foot.intersection(net_ocean).intersection(rect).area>0:
                names.add(f"{zone}{suffix}")
    return sorted(names)


def examine(job,request):
    source,wanted,url,lo,hi=job
    headers={"Accept-Encoding":"identity"}
    with requests.head(url,headers=headers,auth=lambda x:x,timeout=(6,12)) as r:
        r.raise_for_status()
        total=int(r.headers["Content-Length"])
        tag=r.headers["ETag"]
    fetched={}
    def grab(a,b):
        if (a,b) not in fetched:
            if sum(t-s+1 for s,t in fetched)+b-a+1>ZONE_BUDGET:
                raise ValueError("Public per-day local catalogue cap exhausted")
            fetched[a,b]=request(url,a,b,etag=tag)
            candidate=fetched[a,b][1]
            if candidate["range"]!=f"bytes {a}-{b}/{total}" or candidate["etag"]!=tag:
                raise ValueError("Changed EarthView Range resource")
        return fetched[a,b][0]
    first=grab(0,SAMPLE-1)
    last=grab(total-SAMPLE,total-1)
    seen=[PATTERN.search(first)[2],list(PATTERN.finditer(last))[-1][2]]
    records={}
    for zone in wanted:
        z=zone.encode()
        if z<seen[0] or z>seen[1]:
            records[zone]=dict(bracket_known=True,name_utc_links=0,edge="strictly_outside_catalogued_zone_limits")
            continue
        if not seen[0]<z<seen[1]:
            records[zone]=dict(bracket_known=False,reason="zone_equals_boundary_sentinel")
            continue
        def bracket(target):
            low,high=0,total-SAMPLE-1
            while high-low>SAMPLE:
                mid=(low+high)//2
                bounds=PATTERN.search(grab(mid,mid+SAMPLE-1))
                if bounds is None:
                    raise ValueError("No verified link within the midpoint range")
                if bounds[2]<target:
                    low=mid
                else:
                    high=mid
            return low,high
        a=max(0,bracket(z)[0]-2*SAMPLE)
        b=min(total-1,bracket(z[:-1]+bytes([z[-1]+1]))[1]+2*SAMPLE)
        body=grab(a,b)
        links=list(PATTERN.finditer(body))
        ordered=[l[2] for l in links]
        if sorted(ordered)!=ordered or not ordered[0]<z<ordered[-1]:
            raise ValueError("Full local zone cannot be bounded by ordered adjacent link names")
        joined=[m for m in links if m[2]==z]
        unique=sorted({parse(k[3].decode()) for k in joined})
        spacetime=[v for v in unique if max(0,(lo-v).total_seconds(),(v-hi).total_seconds())<=UTC_DELTA]
        records[zone]=dict(bracket_known=True,selected_bytes=b-a+1,name_utc_links=len(joined),
            same_day_distinct_utc_starts=len(unique),timing_hits=len(spacetime),
            nearest_seconds_from_radar_interval=None if not unique else min(
                max(0,(lo-v).total_seconds(),(v-hi).total_seconds()) for v in unique),
            candidate_metadata_url=sorted({m[1].decode() for m in joined if parse(m[3].decode()) in spacetime})[:20],
            metadata_candidates_truncated=sum(parse(m[3].decode()) in spacetime for m in joined)>20)
    return dict(official_raw=source,catalogue_url=url,public_day_object_bytes=total,
                prefix_suffix_zones=[x.decode() for x in seen],zones=records,
                live_public_bytes=sum(t-s+1 for s,t in fetched),live_exact_requests=len(fetched),
                byte_receipts=[v[1] for a,v in sorted(fetched.items())])


def main(cache,only):
    source=runpy.run_path(str(HERE/"study.py"))
    probe=runpy.run_path(str(source["REGISTRY"]))
    ocean=shape(json.loads((cache/"ocean.json").read_bytes())["features"][0]["geometry"]).simplify(.025,preserve_topology=True)
    work=[]
    for key,geom in probe["registry"](cache).items():
        suffix=key.rsplit("_",1)[-1].removesuffix(".SAFE")
        if suffix not in CAPS or only and suffix!=only:
            continue
        a,b=[probe["utc"](v) for v in probe["parse"](key)[1:]]
        stamp=str(a.date())
        url=f"{ROOT}{stamp[:4]}/{stamp[:7]}/{stamp}/catalog.json"
        work.append((key,zones(geom,ocean),url,a,b))
    if len(work)!=(1 if only else len(CAPS)) or any(not v[1] for v in work):
        raise ValueError("The five published EarthView-date coastal candidates do not match")
    report=[]
    errors=[]
    def retry(job):
        ranges=HERE.parent/"openaerialmap_rf_coastal_intake"/"airborne_satellite_samples.py"
        fetch=runpy.run_path(str(ranges))["grab"]
        return examine(job,fetch)
    with ThreadPoolExecutor(max_workers=4) as p:
        trials={p.submit(retry,j):j for j in work}
        for resp,j in trials.items():
            try:
                report.append(resp.result())
            except (requests.RequestException, RuntimeError, ValueError, AttributeError) as err:
                errors.append(dict(source=j[0],zones=j[1],cause=str(err)))
    print(len(report),len(errors),[(r["official_raw"][-4:],r["zones"]) for r in report],flush=True)
    source["save"](f"earthview_{only}.json" if only else "earthview.json",dict(
        source_catalogue_span="2022-07-01 through 2022-12-30 inclusive",
        checked=report,failed=errors,nominal_shoreline_weight_is_preselection_only=True,
        no_pixels_or_echoes_read=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("--only", choices=sorted(CAPS))
    args=p.parse_args()
    main(args.cache,args.only)
