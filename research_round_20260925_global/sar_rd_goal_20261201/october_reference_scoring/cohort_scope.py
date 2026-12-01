"""Count overlap between the two registered cohorts without publishing identities."""
from datetime import datetime
import json
from pathlib import Path
import sys
import argparse

from shapely import from_wkb
from shapely.geometry import Point
from shapely.prepared import prep

from score import HERE,collect,position,read_instrument,references
sys.path.insert(0,str(HERE.parent/"independent_pass_inventory"))
from fetch_public import CACHE
from inventory import regional_rings,water_masks
from pyproj import Transformer


def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","blind-cache","geometry","archive"):
        p.add_argument("--"+k,required=True,type=Path)
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    ids=manifest["groups"]
    instrument=read_instrument(args.geometry,ids)
    domains={g:from_wkb((args.blind_cache/f"domain_{g}.wkb").read_bytes()) for g in ids}
    initial_file=HERE.parent/"independent_pass_inventory"/"civilian_counts.json"
    original=json.loads(initial_file.read_text())
    mid=datetime.fromisoformat(original["product_mid_utc"]+"+00:00").timestamp()
    tracks,crc,nrows=collect(args.archive, [t for _,t in instrument.values()]+[mid])
    assert crc==original["archive_member_crc32"] and nrows==original["rows_read_through_crc"]
    dk,sea=water_masks()
    pname=json.loads((CACHE/"root.json").read_text())["attributes"]["l0_name"]
    rows=next(table[pname] for path in CACHE.glob("cmr[0-9]*.json") if pname in (table:=json.loads(path.read_text())))
    raw=regional_rings(rows["points"])
    legal=prep(sea.intersection(dk).intersection(raw))
    initial=set()
    for key,s in tracks.items():
        ll,_=position(s,mid)
        if ll is not None and legal.covers(Point(*ll)):
            initial.add(key)
    fwd=Transformer.from_crs(4326,3035,always_xy=True)
    back=Transformer.from_crs(3035,4326,always_xy=True)
    held,_=references(tracks,instrument,domains,fwd.transform)
    assert len(initial)==original["scopes"]["whole_product_sea_inside_danish_domain"]["bracket_counts"]["30"]
    assert len(held)==json.loads((HERE/"results.json").read_text())["cohort"]["unique_inside_actual"]
    within=set()
    for key,items in held.items():
        if any(legal.covers(Point(*back.transform(*xy))) for xy in items.values()):
            within.add(key)
    data=dict(initial_raw_midtime_count=len(initial),actual_searched_burst_count=len(held),
              shared_distinct_references=len(initial & held.keys()),initial_only=len(initial-held.keys()),
              searched_only=len(held.keys()-initial),actual_with_any_evaluable_position_inside_extra_raw_clip=len(within),
              actual_without_any_evaluable_position_inside_extra_raw_clip=len(held.keys()-within),
              additional_references_without_any_evaluable_position_inside_extra_raw_clip=len(
                  (held.keys()-initial)-within),
              methods_or_workpoints_changed=False,records_exported=False)
    (HERE/"cohort_scope.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
