"""Live public RFInject catalogue cross-check for Danish EEZ acquisitions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

from shapely import make_valid
from shapely.geometry import box, shape
from shapely.ops import unary_union


HERE = Path(__file__).resolve().parent
CATALOGUE = HERE.parent/"norway_rfinject_fresh_2024_coast"/"screen.py"
ZONE_ID = 5674
EXACT_PARENTS = {"s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr",
                 "s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr"}


def run(zones, ocean):
    old = runpy.run_path(str(CATALOGUE))
    records, live = old["population"]()
    footprint_set, source_hash = old["shapes"](records)
    area = old["km2"]
    bounds = box(3,53,18,59)
    zone, = [make_valid(shape(f["geometry"])) for f in old["load"](zones)["features"]
             if f["properties"]["mrgid"] == ZONE_ID]
    if not bounds.covers(zone):
        raise ValueError("The bounding box would clip the established Danish EEZ")
    water = unary_union([make_valid(shape(f["geometry"])).intersection(bounds)
                         for f in old["load"](ocean)["features"]])
    selected = {}
    sea = zone.intersection(water)
    for slave, parent, polygon, authority in footprint_set:
        overlap = zone.intersection(polygon)
        if overlap.is_empty or area(overlap) <= 1e-6:
            continue
        item = dict(bucket_parent=slave, science_product=parent, baseline_authority=authority,
                    intersection_before_NaturalEarth_km2=round(area(overlap),6),
                    nominal_water_intersection_km2=round(area(polygon.intersection(sea)),6))
        selected[slave] = item | {"exact_provider":old["fresh"](item,polygon)}
    if set(selected) != EXACT_PARENTS:
        raise ValueError("Catalogue changed. Re-evaluate candidates before blind-scanning.")
    lock = dict(catalogue=live, checked_official_footprints=len(footprint_set),
        Danish_MarineRegions_EEZ_MRGID=ZONE_ID,
        public_vliz_sha256=sha256(zones.read_bytes()).hexdigest(),
        public_natural_earth_sha256=sha256(ocean.read_bytes()).hexdigest(),
        catalogue_source_sha256=source_hash,
        nominal_public_source_intersections=selected, measured_RD_area_computed_here=False)
    target = HERE/"catalogue_receipt.json"
    target.write_text(json.dumps(lock,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for k,v in selected.items():
        print(k, v["nominal_water_intersection_km2"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("marine_regions",type=Path)
    cli.add_argument("natural_earth_ocean",type=Path)
    args=cli.parse_args()
    run(args.marine_regions,args.natural_earth_ocean)
