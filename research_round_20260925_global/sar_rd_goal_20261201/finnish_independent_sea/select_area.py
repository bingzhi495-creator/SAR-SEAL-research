"""Select one Finnish IW3 segment using measured echo headers and independent catalogs before any track lookup."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import unary_union
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"north_atlantic_source_check"))
from instrument import roots, header, read, write, catalogue_matches

SOURCE="s1b-iw-raw-s-vv-20210922t154939-20210922t155012-028813-03704f.zarr"

def selection(data):
    root=data/HERE.name
    cache=root/"metadata";cache.mkdir(parents=True,exist_ok=True)
    zone,=[v for v in read(data/"independent_public_coastal_pairs/zones.bin")["features"] if v["properties"]["mrgid"]==5676]
    extent=make_valid(shape(zone["geometry"]))
    ocean=read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]
    water=unary_union([make_valid(shape(x["geometry"])).intersection(extent) for x in ocean])
    meta=roots(SOURCE,cache)
    with ThreadPoolExecutor(8) as ex:
        hs=list(ex.map(lambda i:header(SOURCE,i,cache),range(meta["bursts"])))
    resolved,n=catalogue_matches(SOURCE,hs,cache,water)
    assert len({h["i"] for h,a,n in resolved})==len(resolved)
    eligible=[v for v in resolved if v[0]["swath"]=="IW3" and v[0]["shape"][0]>=1000 and v[1][4]>0]
    if eligible:
        h,a,_=max(eligible,key=lambda v:(v[1][4],-v[0]["i"]))
        chosen=dict(group=h["i"],raw_pulses=h["shape"][0],raw_fast_samples=h["shape"][1],
              official_focus_id=a[0],finnish_sea_in_footprint_km2=a[4],catalogue_iou=a[7],
              first_utc=h["first"].isoformat(),last_estimated_utc=h["last_estimate"].isoformat())
        write(root/"selected_geometry.json",a[6].__geo_interface__)
    else:chosen=None
    rows=[dict(group=h["i"],swath=h["swath"],pulses=h["shape"][0],finnish_water_km2=a[4],iou=a[7]) for h,a,_ in resolved]
    write(HERE/"selection.json",dict(date="2021-09-22",source=SOURCE,archive_groups=meta["bursts"],
        time_overlaps=n,unique_resolved=len(resolved),eligible_count=len(eligible),
        read_any_ship_reference=False,selection=chosen,all_resolved=rows))
    return chosen

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    print(selection(p.parse_args().data))
