"""Repeat the first Norwegian reference catalogue and check the Finnish ranking before track association."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import unary_union

from select_area import HERE,SOURCE,read,write,header,roots,catalogue_matches


def check(data):
    north=HERE.parent/"north_atlantic_source_check"
    region=read(north/"instrument.json")["measured_dates"]["2024-03-11"]
    old=data/north.name
    prod="s1a-iw-raw-s-vh-20240311t154317-20240311t154350-052936-06685c.zarr"
    cache=old/"instrument_cache"
    ch=roots(prod,cache)
    with ThreadPoolExecutor(4) as pool:
        hs=list(pool.map(lambda n:header(prod,n,cache),range(ch["bursts"])))
    zone,=[v for v in read(old/"zones.geojson")["features"] if v["properties"]["mrgid"]==5686]
    border=make_valid(shape(zone["geometry"]))
    sea=read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]
    water=unary_union([make_valid(shape(f["geometry"])).intersection(border) for f in sea])
    observed,nt=catalogue_matches(prod,hs,cache,water)
    stored={f["properties"]["index"]:f for f in read(cache/prod/"matched_local.geojson")["features"]}
    assert region["catalog"]["time_overlap_matches"]==nt and set(stored)=={h["i"] for h,a,n in observed}
    for h,a,n in observed:
        s=stored[h["i"]]["properties"]
        assert s["focused_id"]==a[0] and abs(s["norwegian_water_km2"]-a[4])<1.e-8 and s["official_time_overlap_candidates"]==n
    full=read(HERE/"selection.json");chosen=read(HERE/"extension.json")["selection"]
    iw3=[a for a in full["all_resolved"] if a["swath"]=="IW3" and a["pulses"]>=1000]
    all_g=[v for v in full["all_resolved"] if v["pulses"]>=1000 and v["finnish_water_km2"]>0]
    assert iw3 and max(v["finnish_water_km2"] for v in iw3)==0 and full["selection"] is None
    order=sorted(all_g,key=lambda v:(-v["finnish_water_km2"],v["group"]))
    assert chosen["group"]==order[0]["group"] and chosen["group"]==3
    write(HERE/"catalogue_verification.json",dict(norway_vh_unchanged_groups=len(stored),
         finland_vv_matched_groups=len(full["all_resolved"]),full_iw3_with_zero_water=len(iw3),
         eligible_full_water_all_swaths=len(order),selected_group=chosen["group"],
         first_water_km2=order[0]["finnish_water_km2"],next_water_km2=order[1]["finnish_water_km2"],ships_read=False))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    check(p.parse_args().data)
