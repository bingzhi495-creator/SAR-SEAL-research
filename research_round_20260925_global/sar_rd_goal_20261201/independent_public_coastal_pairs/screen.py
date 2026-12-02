"""Count public raw-product sea intersections in pre-selected European jurisdictions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import requests
import shapely
from shapely.geometry import box,shape
from shapely.ops import unary_union
from pyproj import Transformer
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
REGION=box(-22,36,35,69)
CODES={"GBR":5696,"IRL":5681,"FRA":5677,"NLD":5668,"FIN":5676,"POL":5687}
project=Transformer.from_crs(4326,3035,always_xy=True).transform


def read(p):
    return json.loads(p.read_bytes())


def write(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf8")


def km2(g):
    return transform(project,shapely.segmentize(g,.02)).area/1e6 if not g.is_empty else 0


def masks(cache,data):
    file=cache/"zones.bin"
    if not file.exists():
        params={"service":"WFS","version":"1.0.0","request":"GetFeature","typeName":"MarineRegions:eez",
            "outputFormat":"application/json","CQL_FILTER":"iso_ter1 IN ('FIN','GBR','IRL','FRA','NLD','POL') AND BBOX(the_geom,-22,36,35,69)"}
        r=requests.get("https://geo.vliz.be/geoserver/MarineRegions/ows",params=params,timeout=100,auth=lambda req:req)
        r.raise_for_status();file.write_bytes(r.content)
    features=read(file)["features"]
    zones={c:shapely.make_valid(shape(next(f for f in features if f["properties"]["mrgid"]==ident)["geometry"])).intersection(REGION)
           for c,ident in CODES.items()}
    sea=unary_union([shapely.make_valid(shape(f["geometry"])).intersection(REGION) for f in
                      read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]])
    return {k:v.intersection(sea) for k,v in zones.items()}


def list_raw(projectroot, data):
    import sys
    sys.path.insert(0,str(HERE.parent/"north_atlantic_source_check"))
    from coverage import rings,product_match
    bank=data/"independent_pass_inventory/catalog_cache"
    cmr={k:x for f in bank.glob("cmr*.json") for k,x in read(f).items()}
    raw={}
    with (projectroot/"independent_pass_inventory/inventory.csv").open(encoding="utf8") as f:
        for y in csv.DictReader(f):
            name=y["official_echo_collection"]
            hits=[item for k,item in cmr.items() if product_match(k,name)]
            if hits:
                q,=hits
                g=rings(q["points"])
            else:
                start=name.split("-")[5].upper()
                q,=[row for row in read(bank/("cdse_"+start+".json"))["value"] if product_match(row["Name"],name)]
                g=rings(q["GeoFootprint"]["coordinates"])
            raw[name]=g.intersection(REGION)
    assert len(raw)==145
    return raw


def run(projectroot,data):
    cache=data/HERE.name
    sea=masks(cache,data);rows=list_raw(projectroot,data)
    output={}
    for code,zone in sea.items():
        positive=[]
        for name,footprint in rows.items():
            g=zone.intersection(footprint)
            a=km2(g)
            if a>1e-5:
                positive.append(dict(date=name.split("-")[5][:8],orbit=name.split("-")[7],
                                     polarisation=name.split("-")[4].upper(),nominal_water_km2=round(a,4)))
        output[code]=dict(eez_identifier=CODES[code],acquisitions=len(positive),positive=positive)
    return dict(total_products=len(rows),area_method="Domestic metropolitan EEZ proper intersected with Natural Earth ocean, in European study rectangle, densified at 0.02 degrees before EPSG:3035 equal-area measurement; full parent catalogue bounds, includes previous dates. Excludes joint zones and inland lakes.", countries=output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("project",type=Path);parser.add_argument("data",type=Path)
    a=parser.parse_args()
    write(HERE/"coast_screen.json",run(a.project,a.data))

