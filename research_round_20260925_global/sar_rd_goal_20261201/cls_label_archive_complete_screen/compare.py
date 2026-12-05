"""Crosscheck the authors' complete Table V evaluation list against verified RFInject clocks.

The HAL record is hal-04359761. The table clock values were transcribed from
the publicly readable author manuscript copy. Five leading filenames were
checked separately from the official Zenodo archive's compressed prefix.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from shapely import make_valid
from shapely.geometry import Polygon, shape
from shapely.ops import transform

TABLE_V_COPY = "https://www.scribd.com/document/810702426/paper-hal"
HAL_RECORD = "https://hal.science/hal-04359761"
HAL_METADATA = "https://api.archives-ouvertes.fr/search/?q=halId_s%3Ahal-04359761&wt=json"
PUBLISHED_DATA = "https://zenodo.org/records/10418786"

# Each row is a spacecraft and one UTC date, with all the listed filename clocks.
TABLE_V_TIMES = """
A 0521 084745 084756
A 0702 063238
A 0707 083745
A 0712 063233
A 0719 074600 074613 074628 074638
A 0801 063228 063229 063235
A 0808 062238
A 0818 062238
A 0821 063236
A 0828 062238
A 0908 004106 004119 004130
A 0910 063231 063234
A 0912 220946
A 0915 034601 034604 034630 222001
A 0918 035449 035521 035607 035616 035622
A 0920 063234
B 0509 085722
B 0704 062230
B 0709 083234 083248
B 0710 145840
B 0717 063228
B 0718 155111
B 0719 083234 083238
B 0722 070213
B 0727 063228
B 0813 062230
B 0816 063227
B 0828 083001 083030
B 0909 005948 005951 005956 005959 010014 010028
B 0912 062227
B 0916 040541 040545 040610 040624 040628 040634
"""
VERIFIED_ARCHIVE_PREFIX_CLOCKS = {
    "20220717T063228", "20220918T035521", "20220908T004106",
    "20220918T035449", "20220828T083001",
}


def parse_time(value):
    return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def pass_inventory(cache):
    cases = {}
    for i in range(15):
        cases.update(json.loads((cache / f"cmr{i}.json").read_bytes()))
    parents = {
        key: make_valid(Polygon(max(row["points"], key=len))) for key, row in cases.items()
    }
    extra, = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
    parents[extra["Name"].removesuffix(".SAFE")] = shape(extra["GeoFootprint"])
    if len(parents) != 145:
        raise ValueError("Unexpected number of verified RFInject products")
    return parents


def table_clocks():
    clocks = []
    for line in TABLE_V_TIMES.strip().splitlines():
        spacecraft, day, *times = line.split()
        clocks.extend((f"S2{spacecraft}", f"2022{day}T{clock}") for clock in times)
    if len(set(clocks)) != 60:
        raise ValueError("Expected 60 unique Table V clocks")
    if not VERIFIED_ARCHIVE_PREFIX_CLOCKS <= {clock for _, clock in clocks}:
        raise ValueError("Archive prefix differs from transcribed author table")
    return clocks


def extent_by_name(name):
    return [parse_time(v) for v in name.split("_")[5:7]]


def time_join(clocks, parents):
    joins = []
    for sensor, tag in clocks:
        stamp = parse_time(tag)
        for parent in parents:
            begin, end = extent_by_name(parent)
            if stamp.date() != begin.date():
                continue
            delta = max((begin - stamp).total_seconds(), (stamp - end).total_seconds(), 0)
            joins.append({
                "optical_platform": sensor,
                "author_filename_utc": stamp.isoformat(),
                "rf_parent": parent,
                "seconds_from_parent_time_interval": int(delta),
            })
    return sorted(joins, key=lambda x: x["seconds_from_parent_time_interval"])


def check_ocean(cache, footprint):
    raw, = json.loads((cache / "ocean.json").read_bytes())["features"]
    ocean = make_valid(shape(raw["geometry"]))
    distance_scale = 111.32 * math.cos(math.radians(footprint.centroid.y))

    def local_km(x, y):
        return x * distance_scale, y * 110.57

    return {
        "has_nominal_coast_water_intersection": footprint.intersection(ocean).area > 0,
        "approximate_distance_to_published_ocean_km": round(
            transform(local_km, footprint).distance(transform(local_km, ocean)), 3
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_cmr_cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    clocks = table_clocks()
    parents = pass_inventory(args.public_cmr_cache)
    joined = time_join(clocks, parents)
    close = [r for r in joined if r["seconds_from_parent_time_interval"] <= 180]
    near_raw = {r["rf_parent"] for r in close}
    info = {
        "official_HAL_record": HAL_RECORD,
        "official_HAL_metadata": HAL_METADATA,
        "author_manuscript_copy": TABLE_V_COPY,
        "data_release": PUBLISHED_DATA,
        "table_v_scene_count": len(clocks),
        "appearance_range": sorted((min([x[1] for x in clocks]), max([x[1] for x in clocks]))),
        "unique_UTC_days": len({x[1][:8] for x in clocks}),
        "by_platform": dict(Counter(x[0] for x in clocks)),
        "archive_prefix_verified_count": len(VERIFIED_ARCHIVE_PREFIX_CLOCKS),
        "remaining_archive_directories_not_read": 60 - len(VERIFIED_ARCHIVE_PREFIX_CLOCKS),
        "rf_parent_count": len(parents),
        "same_utc_date_join": joined,
        "strictly_in_raw_clock_interval": sum(r["seconds_from_parent_time_interval"] == 0 for r in joined),
        "time_matches_with_180s_extension": len(close),
        "near_cases_parent_ocean_geometry": {
            name: check_ocean(args.public_cmr_cache, parents[name]) for name in near_raw
        },
        "labels_admitted": 0,
        "coverage_admitted_km2": 0,
        "source_clock_type": "author derivative filename metadata, no sub-frame exposure inference",
    }
    args.out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
