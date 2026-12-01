"""Intersect verified historical echo footprints with published Norwegian maritime zones and US ocean waters."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from pyproj import Transformer
import requests
from shapely import make_valid, segmentize
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
ZONES = {"norway":5686,"svalbard":33181,"jan_mayen":8437,"joint_sweden":48977,"joint_russia":64459}
BASE = "https://geo.vliz.be/geoserver/MarineRegions/ows"
REGIONS = {"northern":box(-40,52,75,86),"us48":box(-129,24,-65,50)}
AREAS = Transformer.from_crs(4326,6933,always_xy=True).transform


def projected_km2(poly):
    return transform(AREAS,segmentize(poly,.025)).area/1e6 if not poly.is_empty else 0.


def product_match(name, ident):
    sat, _, _, _, _, first, last, orbit, take = ident[:-5].upper().split("-")
    return name.startswith(sat+"_IW_RAW__") and f"_{first}_{last}_{orbit}_{take}_" in name


def rings(points):
    result=[]
    for path in points:
        xy=np.asarray(path)
        lon=np.rad2deg(np.unwrap(np.deg2rad(xy[:,0])))
        lon-=360*np.floor((lon.mean()+180)/360)
        result.append(make_valid(Polygon(np.c_[lon,xy[:,1]])))
    return unary_union(result)


def main(project,data):
    private=data/HERE.name
    private.mkdir(exist_ok=True)
    cache=data/"independent_pass_inventory/catalog_cache"
    zone_path=private/"zones.geojson"
    params={"service":"WFS","version":"1.0.0","request":"GetFeature","typeName":"MarineRegions:eez",
            "outputFormat":"application/json","CQL_FILTER":"mrgid IN ("+",".join(map(str,ZONES.values()))+")"}
    if not zone_path.exists():
        r=requests.get(BASE,params=params,timeout=45)
        r.raise_for_status(); result=r.json()
        assert {z["properties"]["mrgid"] for z in result["features"]}==set(ZONES.values())
        zone_path.write_bytes(r.content)
    zonejson=json.loads(zone_path.read_bytes())
    zones={z["properties"]["mrgid"]:make_valid(shape(z["geometry"])) for z in zonejson["features"]}
    assert all(REGIONS["northern"].covers(z) for z in zones.values())
    old=list(csv.DictReader((project/"independent_pass_inventory/inventory.csv").open(encoding="utf8")))
    sources={}
    for name in cache.glob("cmr*.json"):
        sources.update(json.loads(name.read_bytes()))
    ocean=json.loads((cache/"ocean.json").read_bytes())["features"]
    waters={k:unary_union([make_valid(shape(r["geometry"])).intersection(region) for r in ocean]) for k,region in REGIONS.items()}
    totals=Counter(); hits=[]
    for row in old:
        name=row["official_echo_collection"]
        candidates=[v for k,v in sources.items() if product_match(k,name)]
        if not candidates:
            cdse,=cache.glob("cdse_"+name.split("-")[5].upper()+".json")
            v,=[v for v in json.loads(cdse.read_bytes())["value"] if product_match(v["Name"],name)]
            footprint=rings(v["GeoFootprint"]["coordinates"])
        else:
            candidate,=candidates
            footprint=rings(candidate["points"])
        assert footprint.area>0
        totals["sources"]+=1
        if footprint.intersects(REGIONS["us48"]):
            totals["in_us_rectangle"]+=1
            ocean48=footprint.intersection(waters["us48"])
            totals["us_with_positive_ocean_area"]+=int(projected_km2(ocean48)>.0001)
        if not footprint.intersects(REGIONS["northern"]):continue
        totals["in_northern_rectangle"]+=1
        water=footprint.intersection(waters["northern"])
        areas={k:projected_km2(water.intersection(zones[i])) for k,i in ZONES.items()}
        if max(areas.values())>.0001:
            hits.append(dict(day=row["date_utc"],polarization=row["polarization"],
                             previously_danish=float(row["danish_sea_overlap_km2"])>0,
                             zone_overlap_km2={k:round(v,3) for k,v in areas.items() if v>.0001}))
    assert totals["sources"]==145
    result=dict(verified_product_count=totals["sources"],broad_rectangle_counts=dict(totals),zone_ids=ZONES,
                intersecting_products=hits,intersecting_count=len(hits),ais_orders=0,ais_positions_scored=0,
                new_audited_sea_km2=0,marine_region_endpoint=BASE+"?"+urlencode(params))
    (HERE/"coverage.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)
