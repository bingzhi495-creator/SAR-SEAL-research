"""Time bracket public historical track vertices on actual archive and water polygons."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timedelta,timezone
import csv
import json
from pathlib import Path

import numpy as np
import requests
from shapely import make_valid
from shapely.geometry import Point,shape
from shapely.ops import unary_union

from coverage import HERE, product_match, rings

SERVICE="https://kystdatahuset.kystverket.no/ws"
DAY="2024-03-11"


def write(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


def timestamp(text):
    instant=datetime.fromisoformat(text.replace("Z","+00:00"))
    return instant.astimezone(timezone.utc).replace(tzinfo=None) if instant.tzinfo is not None else instant


def info(project,data):
    private=data/"independent_pass_inventory/catalog_cache"
    src=project/"independent_pass_inventory/inventory.csv"
    with src.open(encoding="utf8") as stream:row,=[r for r in csv.DictReader(stream) if r["date_utc"]==DAY]
    name=row["official_echo_collection"]
    regist={}
    for f in private.glob("cmr*.json"):regist.update(json.loads(f.read_bytes()))
    ref,=[meta for key,meta in regist.items() if product_match(key,name)]
    geom=rings(ref["points"])
    t0,t1=[datetime.strptime(x,"%Y%m%dt%H%M%S") for x in name.split("-")[5:7]]
    zone=unary_union([make_valid(shape(rec["geometry"])) for rec in json.loads((data/HERE.name/"zones.geojson").read_bytes())["features"]])
    ocean=unary_union([make_valid(shape(rec["geometry"])).intersection(geom.envelope) for rec in json.loads((private/"ocean.json").read_bytes())["features"]])
    return name,geom,geom.intersection(zone).intersection(ocean),t0,t1


def read_vertices(cache,name,geom,t0,t1):
    path=cache/"historical_vertices.json"
    if path.exists():return json.loads(path.read_bytes())
    bounds=geom.bounds
    q={"bbox":",".join(f"{v:.5f}" for v in bounds),"start":(t0-timedelta(minutes=2)).strftime("%Y%m%d%H%M"),
       "end":(t1+timedelta(minutes=3)).strftime("%Y%m%d%H%M"),"minSpeed":0}
    r=requests.post(SERVICE+"/api/ais/positions/within-bbox-time",json=q,timeout=30)
    r.raise_for_status();j=r.json()
    assert j["success"] is True
    rows=[]
    for m in j["data"]:
        key,t,lon,lat=m[:4]
        assert timestamp(t).date()==t0.date() and geom.envelope.covers(Point(lon,lat))
        rows.append([key,t,lon,lat])
    write(path,rows)
    return rows


def types(cache,ids,t0):
    path=cache/"reported_types.json"
    if path.exists():return json.loads(path.read_bytes())
    start=t0.replace(hour=0,minute=0,second=0)
    q={"mmsiIds":sorted(ids),"start":start.strftime("%Y%m%d%H%M"),"end":(start+timedelta(days=1)).strftime("%Y%m%d%H%M")}
    r=requests.post(SERVICE+"/api/ais/statinfo/for-mmsis-time",json=q,timeout=35)
    out={"http":r.status_code,"known":{}}
    if r.ok:
        j=r.json()
        out["success"]=j.get("success")
        out["response_message"]=(j.get("msg") or "")[:200]
        if isinstance(j.get("data"),list):
            out["rows_returned"]=len(j["data"])
            for row in j["data"]:
                if isinstance(row,dict) and row.get("mmsi") in ids:
                    k=str(row["mmsi"])
                    values=[str(row.get(f) or "") for f in ("type","shiptypelevel5","statcode5")]
                    if values not in out["known"].setdefault(k,[]):out["known"][k].append(values)
    write(path,out);return out


def civilian(records):
    kinds=set()
    for val,more,code in records:
        text=(val+" "+more).lower()
        if "cargo" in text or "bulk carrier" in text or "container ship" in text:kinds.add("cargo")
        if "tanker" in text:kinds.add("tanker")
        if "passenger" in text or "ferry" in text:kinds.add("passenger")
        if "fishing" in text or "trawler" in text:kinds.add("fishing")
        if "tug" in text:kinds.add("tug")
        if val.strip().isdigit():
            v=int(val)
            kind="cargo" if 70<=v<=79 else "tanker" if 80<=v<=89 else "passenger" if 60<=v<=69 else "fishing" if v==30 else "tug" if v==52 else None
            if kind:kinds.add(kind)
    return next(iter(kinds)) if len(kinds)==1 else None


def positions(tracks,t,limit):
    out={}
    for k,items in tracks.items():
        left=[ts for ts in items if ts<=t]
        right=[ts for ts in items if ts>=t]
        if not left or not right:continue
        a,b=max(left),min(right)
        if max((t-a).total_seconds(),(b-t).total_seconds())>limit or len(items[a])!=1 or len(items[b])!=1:continue
        x=np.asarray(next(iter(items[a])));y=np.asarray(next(iter(items[b])))
        w=0 if a==b else (t-a)/(b-a)
        out[k]=Point(x+w*(y-x))
    return out


def main(project,data):
    cache=data/HERE.name
    name,geom,water,t0,t1=info(project,data)
    rows=read_vertices(cache,name,geom,t0,t1)
    tracks=defaultdict(lambda:defaultdict(set))
    for k,t,x,y in rows:tracks[k][timestamp(t)].add((x,y))
    catalog=types(cache,set(tracks),t0)
    civil={k:civilian(catalog["known"].get(str(k),[])) for k in tracks}
    reports={}
    for key,t in (("first",t0),("middle",t0+(t1-t0)/2),("last",t1)):
        sub={}
        for window in (15,30,60,120):
            pos=positions(tracks,t,window)
            full={k:p for k,p in pos.items() if geom.covers(p)}
            sea={k:p for k,p in full.items() if water.covers(p)}
            sub[str(window)]=dict(interpolable_in_rectangle=len(pos),actual_raw_footprint=len(full),
                    norwegian_water=len(sea),accepted_civilian_types=dict(Counter(civil[k] for k in sea if civil[k])),
                    unknown_or_outside_five_types=sum(civil[k] is None for k in sea))
        reports[key]=sub
    output=dict(day=DAY,api_vertices=len(rows),distinct_track_keys=len(tracks),
                positions_inside_raw_footprint=sum(geom.covers(Point(x,y)) for _,_,x,y in rows),
                positions_inside_norwegian_water=sum(water.covers(Point(x,y)) for _,_,x,y in rows),
                duplicate_time_conflicts=sum(len(v)>1 for a in tracks.values() for v in a.values()),
                static_request={k:v for k,v in catalog.items() if k!="known"},
                track_keys_with_any_static_record=len(catalog["known"]),civilian_types_for_all_query_keys=dict(Counter(v for v in civil.values() if v)),
                windows=reports,audited_sea_km2=0,scored_rd_detections=0)
    write(HERE/"time_brackets.json",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)
