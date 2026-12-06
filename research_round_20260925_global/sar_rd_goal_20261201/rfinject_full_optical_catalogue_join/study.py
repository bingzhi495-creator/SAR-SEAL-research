"""Screen public optical acquisitions against the exact 145 ordinary RFInject parent polygons."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from time import sleep
from urllib.parse import urljoin,urlparse

import requests
import shapely
from shapely.geometry import box,shape
from shapely.ops import unary_union,transform
from pyproj import Transformer


HERE=Path(__file__).resolve().parent
REGISTRY=HERE.parent/"sarfish_holdout_honduras_reference"/"probe.py"
SOURCE=(
    "https://maxar-opendata.s3.amazonaws.com/events/catalog.json",
    "https://vantor-opendata.s3.amazonaws.com/events/catalog.json",
)
STAC="https://earth-search.aws.element84.com/v1/search"
COLLECTIONS=("sentinel-2-l2a","landsat-c2-l2")
WINDOW=timedelta(seconds=180)
AREA=Transformer.from_crs(4326,6933,always_xy=True).transform


def iso(t):
    return t.isoformat().replace("+00:00","Z")


def utc(t):
    t=re.sub(r"\.(\d+)(?=Z|[+-]\d\d:\d\d|$)", lambda m: "."+m[1][:6].ljust(6,"0"),t)
    d=datetime.fromisoformat(t.replace("Z","+00:00"))
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d


def get(url,cap,params=None):
    last=None
    for retry in range(3):
        try:
            with requests.get(url,params=params,stream=True,auth=lambda z:z,timeout=(7,17),
                              headers={"Accept-Encoding":"identity"}) as r:
                r.raise_for_status()
                if "Content-Length" in r.headers and int(r.headers["Content-Length"])>cap:
                    raise ValueError("Bounded metadata limit exceeded")
                body=r.raw.read(cap+1,decode_content=True)
                if len(body)>cap:
                    raise ValueError("Oversize body")
                return json.loads(body),dict(url=r.url,http=r.status_code,body_bytes=len(body),
                                           sha256=sha256(body).hexdigest())
        except (requests.RequestException, TimeoutError) as err:
            last=err
            sleep(retry+1)
    raise RuntimeError(f"Public catalog response unavailable {url}: {last}")


def fit_time(a,b,lo,hi):
    return a-WINDOW<=hi and lo<=b+WINDOW


def observation(item):
    p=item["properties"]
    if p.get("start_datetime") and p.get("end_datetime"):
        return utc(p["start_datetime"]),utc(p["end_datetime"])
    stamp=utc(p["datetime"])
    return stamp,stamp


def earth(name,footprint,a,b,ocean):
    q=dict(collections=",".join(COLLECTIONS),bbox=",".join(str(v) for v in footprint.bounds),
           datetime="/".join((iso(a-WINDOW),iso(b+WINDOW))),limit=60)
    data,r=get(STAC,800_000,q)
    counts=data.get("context",{})
    if data["type"]!="FeatureCollection" or counts.get("matched")!=len(data["features"]):
        raise ValueError("Earth Search STAC response unbounded or malformed")
    keep=[]
    for item in data["features"]:
        c,e=observation(item)
        if item["collection"] not in COLLECTIONS or not fit_time(a,b,c,e):
            continue
        g=shapely.make_valid(shape(item["geometry"]))
        bound=footprint.intersection(g)
        if bound.area>0:
            water=bound.intersection(ocean)
            keep.append(dict(id=item["id"],collection=item["collection"],first_utc=iso(c),last_utc=iso(e),
                             parent_intersection_km2=round(transform(AREA,bound).area/1e6,5),
                             nominal_water_km2=round(transform(AREA,water).area/1e6,5),
                             product_cloud_percent=item["properties"].get("eo:cloud_cover"),
                             item_asset_names=sorted(item["assets"])))
    return dict(source=name,features=len(data["features"]),exact_intersections=keep,receipt=r)


def has_geometry(collection):
    boxes=collection["extent"]["spatial"]["bbox"]
    if not boxes or any(len(b)!=4 for b in boxes):
        raise ValueError("Expected a non-empty table of ordinary 2D extent bounds")
    return unary_union([box(*b) for b in boxes])


def time_extent(collection):
    for a,b in collection["extent"]["temporal"]["interval"]:
        if a and b:
            yield utc(a),utc(b)
        else:
            raise ValueError("Unbounded event temporal interval")


def event_catalog(url):
    j,r=get(url,45_000)
    if j["type"]!="Catalog":
        raise ValueError("Unexpected optical archive catalogue")
    links=[urljoin(url,x["href"]) for x in j["links"] if x["rel"]=="child"]
    return links,r


def fix_links(source,links):
    return [urljoin(source,x["href"]) for x in links if x["rel"] in ("child","item")]


def event_collection(url,registry):
    j,r=get(url,1_150_000)
    if j["type"]!="Collection":
        raise ValueError("Archive child is not a collection")
    g=has_geometry(j)
    periods=list(time_extent(j))
    both=[k for k,(p,a,b) in registry.items()
          if any(fit_time(a,b,c,d) for c,d in periods) and g.intersects(p) and g.intersection(p).area>0]
    return dict(public_collection=j["id"],joint_envelope_names=both,
                public_child_or_item_count=len(fix_links(url,j["links"])), receipt=r),(
        fix_links(url,j["links"]) if both else [])


def children(event,links,registry,ocean):
    parent={k:registry[k] for k in event["joint_envelope_names"]}
    maximum=600
    if len(links)>maximum:
        return dict(state="event_children_exceed_fixed_limit",limit=maximum,actual=len(links),items=[])
    out=[]
    bytes_read=0
    remaining=[]
    failures=[]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futures={ex.submit(get,u,1_000_000):u for u in links}
        for f in as_completed(futures):
            url=futures[f]
            try:
                child,meta=f.result()
                bytes_read+=meta["body_bytes"]
                is_item=child["type"]=="Feature"
                if is_item:
                    geometry=shape(child["geometry"])
                    periods=[observation(child)]
                else:
                    geometry=has_geometry(child)
                    periods=list(time_extent(child))
                for k,(p,a,b) in parent.items():
                    if not any(fit_time(a,b,c,d) for c,d in periods) or not p.intersects(geometry):
                        continue
                    water=p.intersection(geometry).intersection(ocean)
                    row=dict(source=k,object=child["id"],metadata_url=url,
                             utc_intervals=[[iso(lo),iso(hi)] for lo,hi in periods],
                             same_window_nominal_water_km2=round(transform(AREA,water).area/1e6,5),
                             receipt=meta)
                    if is_item:
                        row["assets"]=sorted(child["assets"])
                        out.append(row)
                    else:
                        remaining.append(row | {"links":fix_links(url,child["links"])})
            except (ValueError,RuntimeError,KeyError) as err:
                failures.append(dict(metadata_url=url,error=str(err)))
    return dict(state="checked_all_immediate_children",count=len(links),bytes_read=bytes_read,
                near_time_items=sorted(out,key=lambda x:(x["source"],x["object"])),
                nested_collections_requiring_item_check=sorted(remaining,key=lambda x:(x["source"],x["object"])),
                failures=sorted(failures,key=lambda x:x["metadata_url"]))


def run(cache,only):
    probe=runpy.run_path(str(REGISTRY))
    all_raw=probe["registry"](cache)
    registry={k:(foot,*[probe["utc"](v) for v in probe["parse"](k)[1:]]) for k,foot in all_raw.items()}
    ocean=shape(json.loads((cache/"ocean.json").read_bytes())["features"][0]["geometry"]).simplify(.025,preserve_topology=True)
    if only!="maxar":
        rows=[]
        failures=[]
        with ThreadPoolExecutor(max_workers=8) as ex:
            jobs={ex.submit(earth,k,p,a,b,ocean):k for k,(p,a,b) in registry.items()}
            for f in as_completed(jobs):
                try:
                    rows.append(f.result())
                except (ValueError,RuntimeError,KeyError) as err:
                    failures.append(dict(source=jobs[f],error=str(err)))
        control=earth("same_region_later_time_positive_control",box(12,54,14,56),
                      utc("2024-04-03T10:33:00Z"),utc("2024-04-03T10:48:00Z"),ocean)
        if not control["exact_intersections"]:
            raise ValueError("Earth Search failed an established positive control")
        print("Earth",len(rows),len(failures),sum(len(x["exact_intersections"]) for x in rows),flush=True)
        save("earth_search.json",dict(complete_known_parent_count=len(registry),searched=len(rows),failures=failures,
              positive_control=control,nominal_water_is_only_preselection=True,total_echo_or_optical_pixel_bytes=0,
              queries=sorted(rows,key=lambda a:a["source"])))
    if only!="earth":
        root=[]
        urls=[]
        for u in SOURCE:
            links,meta=event_catalog(u)
            root.append(meta|{"children":len(links)})
            urls.extend(links)
        events=[]
        failed=[]
        with ThreadPoolExecutor(max_workers=8) as ex:
            fs={ex.submit(event_collection,u,registry):u for u in urls}
            for future in as_completed(fs):
                try:
                    events.append(future.result())
                except (ValueError,RuntimeError,KeyError) as err:
                    failed.append(dict(metadata_url=fs[future],error=str(err)))
        checks=[]
        for info,links in events:
            if info["joint_envelope_names"]:
                checks.append(dict(event=info["public_collection"],probe=children(info,links,registry,ocean)))
        print("Maxar/Vantor",len(events),len(failed),"joint envelopes",len(checks),
              [(x["event"],len(x["probe"].get("near_time_items",[])),
               len(x["probe"].get("nested_collections_requiring_item_check",[]))) for x in checks],flush=True)
        save("commercial_public.json",dict(parent_count=len(registry),catalogues=root,
              event_collections=sorted([row for row,_ in events],key=lambda x:x["public_collection"]),
              failed=sorted(failed,key=lambda x:x["metadata_url"]),joint_envelope_followup=checks,
              imagery_or_waveform_bytes=0))


def save(name,value):
    path=HERE/name
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--only",choices=("earth","maxar"))
    args=parser.parse_args()
    run(args.cache,args.only)
