"""Select the largest materially covered Finnish full burst after IW3-only returned no sea."""
from pathlib import Path
import argparse
from select_area import HERE,SOURCE,selection,read,write,roots,header,catalogue_matches,shape,make_valid,unary_union
from concurrent.futures import ThreadPoolExecutor

def run(data):
    first=read(HERE/"selection.json")
    assert first["selection"] is None
    ranked=sorted((v for v in first["all_resolved"] if v["pulses"]>=1000 and v["finnish_water_km2"]>0),
                  key=lambda r:(-r["finnish_water_km2"],r["group"]))
    folder=data/HERE.name;cache=folder/"metadata"
    source=roots(SOURCE,cache)
    with ThreadPoolExecutor(6) as ex:
        headers=list(ex.map(lambda g:header(SOURCE,g,cache),range(source["bursts"])))
    zone,=[f for f in read(data/"independent_public_coastal_pairs/zones.bin")["features"] if f["properties"]["mrgid"]==5676]
    border=make_valid(shape(zone["geometry"]))
    seas=read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]
    water=unary_union([make_valid(shape(f["geometry"])).intersection(border) for f in seas])
    resolved,_=catalogue_matches(SOURCE,headers,cache,water)
    h,a,n=max((v for v in resolved if v[0]["shape"][0]>=1000 and v[1][4]>0),key=lambda v:(v[1][4],-v[0]["i"]))
    assert h["i"]==ranked[0]["group"] and n==1 and abs(a[4]-ranked[0]["finnish_water_km2"])<1e-6
    sel=dict(group=h["i"],swath=h["swath"],raw_pulses=h["shape"][0],raw_fast_samples=h["shape"][1],
             official_focus_id=a[0],finnish_sea_in_footprint_km2=a[4],catalogue_iou=a[7],
             first_utc=h["first"].isoformat(),last_estimated_utc=h["last_estimate"].isoformat())
    write(folder/"selected_geometry.json",a[6].__geo_interface__)
    write(HERE/"extension.json",dict(source=SOURCE,eligible=len(ranked),read_any_ship_reference=False,selection=sel))
    print(sel)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);run(p.parse_args().data)
