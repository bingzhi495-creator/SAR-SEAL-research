"""Compare ordinary geometry only: native product, focused bursts, blind search interiors."""
import argparse
import json

from shapely import from_wkb, make_valid
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from fetch_public import CACHE, HERE
from inventory import REGION, projected, regional_rings, store, water_masks
from pathlib import Path


def measure(g):
    return round(g.area/1e6,6)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("footprints",type=Path)
    parser.add_argument("domains",type=Path)
    args=parser.parse_args()
    root=HERE.parent/"october_independent_pass"
    declared=json.loads((root/"domain.json").read_text(encoding="utf-8"))
    assert declared["source_crs"]=="EPSG:3035" and declared["uses_broadcast"] is False
    ids=declared["groups"]
    members=json.loads(args.footprints.read_text(encoding="utf-8"))["features"]
    focused={r["properties"]["index"]:shape(r["geometry"]) for r in members if r["properties"]["index"] in ids}
    assert set(focused)==set(ids) and all(f.is_valid for f in focused.values())
    dk,region_sea=water_masks()
    assert dk.is_valid and region_sea.is_valid
    broad=unary_union(list(focused.values()))
    assert REGION.covers(dk) and REGION.covers(broad)
    norm=regional_rings([list(p.exterior.coords) for p in focused.values()])
    focused_ring_delta=projected(norm.symmetric_difference(broad)).area/1e6
    assert focused_ring_delta < .00001, focused_ring_delta
    actual_water=unary_union([make_valid(shape(r["geometry"])).intersection(dk) for r in
                              json.loads((CACHE/"ocean.json").read_text(encoding="utf-8"))["features"]])
    audit_water=region_sea.intersection(dk)
    delta_water=projected(actual_water.symmetric_difference(audit_water).intersection(broad)).area/1e6
    assert delta_water < .00001
    raw_name=json.loads((CACHE/"root.json").read_text(encoding="utf-8"))["attributes"]["l0_name"]
    raw=next(rows[raw_name] for f in CACHE.glob("cmr[0-9]*.json")
             if raw_name in (rows:=json.loads(f.read_text(encoding="utf-8"))))
    raw_geom=regional_rings(raw["points"])
    raw_direct=unary_union([Polygon(coords) for coords in raw["points"]])
    raw_ring_delta=projected(raw_geom.symmetric_difference(raw_direct)).area/1e6
    assert raw_ring_delta < .00001, raw_ring_delta
    domains={g:from_wkb((args.domains/f"domain_{g}.wkb").read_bytes()) for g in ids}
    assert all(p.is_valid for p in domains.values())
    inside=unary_union(list(domains.values()))
    nominal=projected(broad.intersection(actual_water))
    strict=projected(broad.intersection(actual_water).intersection(raw_geom))
    detail={}
    for g in ids:
        legal=projected(focused[g].intersection(actual_water))
        detail[str(g)]=dict(actual_km2=measure(domains[g]),focused_danish_sea_km2=measure(legal),
                            actual_outside_own_focused_danish_sea_km2=measure(domains[g].difference(legal)))
    national=projected(dk)
    marine=projected(region_sea.intersection(REGION))
    footprint=projected(broad)
    summary=dict(
        crs="EPSG:3035", groups=ids, actual_area_km2=measure(inside),
        focused_danish_sea_area_km2=measure(nominal),
        focused_danish_sea_also_clipped_to_whole_raw_product_km2=measure(strict),
        nominal_area_excluded_by_extra_whole_raw_clip_km2=measure(nominal.difference(strict)),
        actual_area_outside_extra_whole_raw_clip_km2=measure(inside.difference(projected(raw_geom))),
        actual_area_inside_registered_focused_danish_sea_km2=measure(inside.intersection(nominal)),
        actual_area_outside_registered_focused_danish_sea_km2=measure(inside.difference(nominal)),
        actual_area_outside_focused_footprint_union_km2=measure(inside.difference(footprint)),
        actual_area_outside_danish_domain_km2=measure(inside.difference(national)),
        actual_area_outside_natural_earth_ocean_km2=measure(inside.difference(marine)),
        nominal_focused_sea_not_searched_km2=measure(nominal.difference(inside)),
        clip_order_symmetric_difference_within_focused_union_km2=delta_water,
        region_covers_all_boundaries=True, normalized_versus_direct_raw_difference_km2=raw_ring_delta,
        normalized_versus_direct_focused_difference_km2=focused_ring_delta,
        per_group=detail, reference_or_alarm_coordinates_read=False)
    assert abs(summary["actual_area_km2"]-declared["combined_exposure_km2"])<1e-5
    store(HERE/"area_alignment.json",summary)


if __name__=="__main__":
    main()
