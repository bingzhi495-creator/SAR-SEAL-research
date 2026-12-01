"""Check documented anonymous historical position lookup for the four overlapping civil observations."""
import argparse
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path

import requests

from coverage import HERE, product_match, rings


def main(project,data):
    included={p["day"] for p in json.loads((HERE/"coverage.json").read_bytes())["intersecting_products"]}
    private=data/"independent_pass_inventory/catalog_cache"
    docs={}
    for f in private.glob("cmr*.json"):docs.update(json.loads(f.read_bytes()))
    with (project/"independent_pass_inventory/inventory.csv").open(encoding="utf8") as src:
        old=list(csv.DictReader(src))
    spec_url="https://kystdatahuset.kystverket.no/ws/swagger/v1/swagger.json"
    document=requests.get(spec_url,timeout=20)
    document.raise_for_status()
    spec=document.json()
    path="/api/ais/positions/within-bbox-time"
    endpoint="https://kystdatahuset.kystverket.no/ws"+path
    descr=spec["paths"][path]["post"]["description"]
    records={}
    for row in old:
        day=row["date_utc"]
        if day not in included:continue
        name=row["official_echo_collection"]
        ref,=[meta for key,meta in docs.items() if product_match(key,name)]
        bounds=rings(ref["points"]).bounds
        start,end=[datetime.strptime(x,"%Y%m%dt%H%M%S") for x in name.split("-")[5:7]]
        q={"bbox":",".join(f"{v:.5f}" for v in bounds),"start":(start-timedelta(minutes=2)).strftime("%Y%m%d%H%M"),
           "end":(end+timedelta(minutes=3)).strftime("%Y%m%d%H%M"),"minSpeed":0}
        try:
            r=requests.post(endpoint,json=q,timeout=25)
            result={"http":r.status_code}
            if r.ok:
                j=r.json()
                result.update(success=j.get("success"),message=(j.get("msg") or "")[:300],
                              returned_array_length=len(j["data"]) if isinstance(j.get("data"),list) else None)
        except requests.RequestException as e:
            result={"request_error":type(e).__name__}
        records[day]=result
    summary={"source":spec_url,"service":"documented public bounding-box lookup",
             "temporary_limit_2026_onward_in_official_description":"only data from 2026-01-01" in descr,
             "historical_tracks_simplified_in_service":"one position per 30 seconds" in descr,
             "free_bulk_order_requires_email":"https://hais.kystverket.no/",
             "ordered_bulk":False,"responses":records}
    (HERE/"ais_availability.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)
