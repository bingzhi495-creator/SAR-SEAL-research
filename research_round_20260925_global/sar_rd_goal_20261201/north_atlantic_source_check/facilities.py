"""Screen an official historical surface-facility register against four public echo footprints."""
import argparse
from collections import Counter
import csv
from datetime import datetime,timezone
import json
from pathlib import Path

import requests
from shapely.geometry import shape
from shapely.ops import unary_union

from coverage import HERE, product_match, rings

ENDPOINT="https://factmaps.sodir.no/api/rest/services/Factmaps/FactMapsED50UTM32/MapServer/307/query"
QUERY="?where=1%3D1&outFields=*&outSR=4326&f=geojson"


def fetch(path,url):
    if path.exists():return json.loads(path.read_bytes())
    r=requests.get(url,timeout=40)
    r.raise_for_status()
    obj=r.json()
    assert "error" not in obj
    path.write_bytes(r.content)
    return obj


def main(project,data):
    cache=data/HERE.name
    index=fetch(cache/"sodir_count.json",ENDPOINT+"?where=1%3D1&returnCountOnly=true&f=pjson")
    first=fetch(cache/"sodir_geometry.json",ENDPOINT+QUERY)
    second=fetch(cache/"sodir_remaining.json",ENDPOINT+QUERY+"&resultOffset=1000")
    assert first.get("exceededTransferLimit") and not second.get("exceededTransferLimit")
    rows=first["features"]+second["features"]
    assert len(rows)==len(set(r["properties"]["OBJECTID"] for r in rows))==index["count"]
    surfaces=[r for r in rows if r["geometry"] and r["properties"]["fclSurface"]=="Y" and r["properties"]["fclFixedOrMoveable"]=="FIXED"]
    cov=json.loads((HERE/"coverage.json").read_bytes())
    days={x["day"] for x in cov["intersecting_products"]}
    zones=unary_union([shape(x["geometry"]).buffer(0) for x in json.loads((cache/"zones.geojson").read_bytes())["features"]])
    source=data/"independent_pass_inventory/catalog_cache"
    docs={}
    for f in source.glob("cmr*.json"):docs.update(json.loads(f.read_bytes()))
    grouped={}
    with (project/"independent_pass_inventory/inventory.csv").open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            day=r["date_utc"]
            if day not in days:continue
            doc,=[v for k,v in docs.items() if product_match(k,r["official_echo_collection"])]
            region=rings(doc["points"]).intersection(zones)
            exposed=[x for x in surfaces if region.covers(shape(x["geometry"]))]
            instant=datetime.strptime(day,"%Y-%m-%d").replace(hour=12,tzinfo=timezone.utc).timestamp()*1000
            local=Counter()
            for record in exposed:
                attrs=record["properties"]
                start,removed,closed=(attrs[k] for k in ("fclStartupDate","fclDateRemoved","fclDateShutdown"))
                if start is None or start<0:local["missing_start"]+=1;continue
                if start>instant:local["not_started"]+=1;continue
                if removed and removed<instant:local["removed_before"]+=1;continue
                local["started_no_recorded_removal_before_pass"]+=1
                if not closed or closed>instant:local["no_recorded_shutdown_before_pass"]+=1
            grouped[day]=dict(in_official_footprint_and_jurisdiction=len(exposed),historical_counts=dict(local))
    result=dict(source=ENDPOINT,server_total=index["count"],unique_records=len(rows),fixed_surface_with_geometry=len(surfaces),
                daily=grouped,radar_matches_scored=0,classification_truth_added=0)
    (HERE/"facility_counts.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)
