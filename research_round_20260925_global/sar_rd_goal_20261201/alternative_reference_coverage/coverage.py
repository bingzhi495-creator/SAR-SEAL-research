"""Audit the same 145 public footprints against U.S. and Australian maritime geography."""
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
import argparse
import csv
import json
import sys

import numpy as np
from shapely import make_valid
from shapely.affinity import translate
from shapely.geometry import Point,Polygon,box,shape
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from acquire_positive import PublicSession,write_atomic

MR="https://geo.vliz.be/geoserver/MarineRegions/ows?"
AU="https://services.arcgis.com/UpqbsAzIhYvD0Asu/arcgis/rest/services/Search_and_Rescue_Regions_view/FeatureServer/2/query?"
ADMIN="https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_countries.geojson"
WORLD=box(-180,-90,180,90)


def cached(url,dest):
    if not dest.exists():
        with PublicSession() as s:
            r=s.get(url,timeout=(12,100));r.raise_for_status()
        if not r.content:raise ValueError("Empty source")
        write_atomic(dest,r.content)
    return json.loads(dest.read_bytes())


def normalized(rings):
    parts=[]
    crosses=False
    for ring in rings:
        x,y=np.asarray(ring).T
        crosses|=bool(np.any(abs(np.diff(x))>180))
        x=np.rad2deg(np.unwrap(np.deg2rad(x)))
        poly=make_valid(Polygon(np.column_stack([x,y])))
        parts.extend(translate(poly,xoff=off).intersection(WORLD) for off in (-360,0,360))
    return unary_union(parts),crosses


def footprints(old):
    index=list(csv.DictReader((BASE/"independent_pass_inventory/inventory.csv").open(encoding="utf-8")))
    names={k:v for f in old.glob("cmr*.json") for k,v in json.loads(f.read_bytes()).items()}
    rows=[]
    for entry in index:
        slug=entry["official_echo_collection"]
        sat,_,_,_,pol,t0,t1,orbit,take=slug[:-5].upper().split("-")
        def match(k):
            return k.startswith(sat+"_IW_RAW__") and f"_{t0}_{t1}_{orbit}_{take}_" in k
        found=[v for k,v in names.items() if match(k)]
        if found:
            r,=found;rings=r["points"]
        else:
            p,=[r for r in json.loads((old/f"cdse_{t0}.json").read_bytes())["value"] if match(r["Name"])]
            assert p["GeoFootprint"]["type"]=="Polygon"
            rings=p["GeoFootprint"]["coordinates"]
        poly,wrap=normalized(rings)
        assert poly.is_valid and not poly.is_empty
        rows.append(dict(slug=slug,start=t0,end=t1,geometry=poly,wrap=wrap))
    assert len(rows)==len({r["slug"] for r in rows})==145
    return rows


def maps(old,new):
    eez=cached(MR+urlencode(dict(service="WFS",version="1.0.0",request="GetFeature",typeName="MarineRegions:eez",
            outputFormat="application/json",CQL_FILTER="iso_sov1='USA' OR iso_sov2='USA' OR iso_sov3='USA'")),new/"us_eez.json")
    au=cached(AU+urlencode(dict(f="geojson",where="Name LIKE '%Australia%'",outFields="Name",outSR=4326,
            returnGeometry="true")),new/"au_srr.json")
    nations=cached(ADMIN,new/"admin.json")
    occ=json.loads((old/"ocean.json").read_bytes())["features"]
    usland=[f for f in nations["features"] if f["properties"]["SOVEREIGNT"]=="United States of America"]
    assert len(usland)>=7 and len(eez["features"])>=10 and {r["properties"]["Name"] for r in au["features"]}=={"Australia","New Caledonia - Australia shared"}
    merge=lambda items:unary_union([make_valid(shape(v["geometry"])) for v in items])
    return dict(land=merge(usland),eez=merge(eez["features"]),aus=merge(au["features"]),ocean=merge(occ)),dict(
        US_land_territories=len(usland),US_maritime_polygons=len(eez["features"]),Australian_SRR_polygons=len(au["features"]))


def run(old,new):
    new.mkdir(parents=True,exist_ok=True)
    rows=footprints(old)
    areas,metadata=maps(old,new)
    test_ring=[(179.,51.),(-179.,51.),(-179.,52.),(179.,52.),(179.,51.)]
    wrapped,crosses=normalized([test_ring])
    assert crosses and abs(wrapped.area-2)<1e-9 and not wrapped.covers(Point(0,51.5))
    assert all(wrapped.covers(Point(lon,51.5)) for lon in (-179.5,179.5))
    ports=((144.5,13.45),(-157.9,21.1),(-66.2,18.6),(-170.7,-14.5),
           (179.7,51.9),(-179.7,51.9))
    assert all(areas["eez"].covers(Point(*p)) for p in ports)
    totals=Counter()
    selected=[]
    for r in rows:
        poly=r["geometry"]
        us=poly.intersection(areas["land"]).area>0
        useez=poly.intersection(areas["eez"]).intersection(areas["ocean"]).area>0
        sea=poly.intersection(areas["ocean"])
        au=poly.intersection(areas["aus"]).area>0
        ausea=sea.intersection(areas["aus"]).area>0
        flags=dict(US_land=us,US_eez_sea=useez,whole_product_any_ocean=sea.area>0,AU_SRR=au,AU_SRR_sea=ausea)
        totals.update({k:int(v) for k,v in flags.items()})
        totals["US_land_and_whole_product_any_ocean"]+=int(us and sea.area>0)
        if us or useez or au:selected.append(dict(slug=r["slug"],start=r["start"],end=r["end"],bounds=list(poly.bounds),**flags))
    write_atomic(new/"geographic_candidates.json",json.dumps(selected).encode())
    result=dict(checked=len(rows),antimeridian_crossing_source_footprints=sum(r["wrap"] for r in rows),
        synthetic_antimeridian_wrap_area_square_degrees=round(wrapped.area,6),
        positive_offshore_jurisdiction_checks=len(ports),maps=metadata,counts=totals)
    write_atomic(HERE/"coverage.json",(json.dumps(result,indent=2)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--inventory-cache",required=True,type=Path)
    ap.add_argument("--cache",required=True,type=Path)
    opts=ap.parse_args()
    run(opts.inventory_cache,opts.cache)
