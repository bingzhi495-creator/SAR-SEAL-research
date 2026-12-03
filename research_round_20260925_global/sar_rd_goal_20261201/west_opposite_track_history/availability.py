"""Query official, anonymous ASF catalogue metadata for two public parent scenes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from io import BytesIO
import json
from math import cos, radians, sin, sqrt
from pathlib import Path

import requests
from shapely.geometry import shape
from shapely.ops import transform, unary_union
from shapely import set_precision


ENDPOINT = "https://api.daac.asf.alaska.edu/services/search/param"
START = "2020-01-01T00:00:00Z"
END = "2020-07-18T23:59:59Z"
MAX_RESULTS = 180
EARTH_RADIUS_M = 6_371_008.8
INTERSECTION_GRID_M = 1.0
PARENTS = {
    "2020-08-24": "S1A_IW_GRDH_1SDV_20200824T052155_20200824T052224_034044_03F3B6_6212",
    "2020-09-10": "S1A_IW_GRDH_1SDV_20200910T053004_20200910T053033_034292_03FC65_77DE",
}


def catalogue(query):
    raw_limit, decoded_limit = 1024 * 1024, 4 * 1024 * 1024
    with requests.get(
        ENDPOINT, params={**query, "output": "geojson"}, stream=True, timeout=(8, 22)
    ) as response:
        response.raise_for_status()
        raw = response.raw.read(raw_limit + 1)
    if len(raw) > raw_limit:
        raise ValueError("Raw response exceeds the 1 MiB metadata bound")
    if raw.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
            decoded = stream.read(decoded_limit + 1)
    else:
        decoded = raw
    if len(decoded) > decoded_limit:
        raise ValueError("Decoded response exceeds 4 MiB")
    return json.loads(decoded)["features"], len(raw)


def local_equal_area(geometry):
    center = geometry.centroid
    lon0, lat0 = radians(center.x), radians(center.y)
    sin0, cos0 = sin(lat0), cos(lat0)

    def project(lon, lat):
        dlon, phi = radians(lon) - lon0, radians(lat)
        sin_phi, cos_phi = sin(phi), cos(phi)
        scale = EARTH_RADIUS_M * sqrt(
            2 / (1 + sin0 * sin_phi + cos0 * cos_phi * cos(dlon))
        )
        return (
            scale * cos_phi * sin(dlon),
            scale * (cos0 * sin_phi - sin0 * cos_phi * cos(dlon)),
        )

    return project


def summarize(parent):
    parent_records, parent_bytes = catalogue({"granule_list": parent})
    if not parent_records:
        raise ValueError("Parent scene missing from catalogue")
    base = parent_records[0]
    direction = base["properties"]["flightDirection"]
    if any(
        row["geometry"] != base["geometry"]
        or row["properties"]["flightDirection"] != direction
        for row in parent_records
    ):
        raise ValueError("Parent catalogue entries disagree")
    opposite = {"ASCENDING": "DESCENDING", "DESCENDING": "ASCENDING"}[direction]
    parent_geometry = shape(base["geometry"])
    rows, historical_bytes = catalogue(
        {
            "platform": "SA,SB",
            "flightDirection": opposite,
            "beamMode": "IW",
            "processingLevel": "GRD_HD",
            "start": START,
            "end": END,
            "maxResults": MAX_RESULTS,
            "intersectsWith": parent_geometry.wkt,
        }
    )
    if len(rows) >= MAX_RESULTS:
        raise ValueError("Historical catalogue may have reached the result limit")
    projected = local_equal_area(parent_geometry)
    target = set_precision(transform(projected, parent_geometry), INTERSECTION_GRID_M)
    by_day, by_track = {}, {}
    daily_track_counts, polarizations = Counter(), Counter()
    seen = set()
    for row in rows:
        props = row["properties"]
        product = props["sceneName"]
        if product in seen:
            continue
        seen.add(product)
        if props["flightDirection"] != opposite or props["processingLevel"] != "GRD_HD":
            raise ValueError("Unexpected flight direction or processing level")
        historical = set_precision(
            transform(projected, shape(row["geometry"])), INTERSECTION_GRID_M
        )
        area = historical.intersection(target)
        if area.area == 0:
            continue
        day, track = props["startTime"][:10], str(props["pathNumber"])
        by_day.setdefault(day, []).append(area)
        by_track.setdefault(track, []).append(area)
        daily_track_counts[track] += 1
        polarizations[props["polarization"]] += 1

    def coverage(areas):
        covered = unary_union([area for area in areas if area.area > 0]).area
        fraction = covered / target.area
        if fraction > 1.00001:
            raise ValueError("Computed coverage exceeds the parent area")
        return round(min(fraction, 1.0), 6)

    day_areas = [unary_union(areas) for _, areas in sorted(by_day.items())]
    track_areas = [unary_union(areas) for _, areas in sorted(by_track.items())]
    two_day_areas = [
        first.intersection(second)
        for i, first in enumerate(day_areas)
        for second in day_areas[i + 1 :]
    ]
    two_track_areas = [
        first.intersection(second)
        for i, first in enumerate(track_areas)
        for second in track_areas[i + 1 :]
    ]
    return {
        "parent": parent,
        "parent_direction": direction,
        "historical_direction": opposite,
        "historical_days": len(by_day),
        "first_historical_day": min(by_day, default=None),
        "last_historical_day": max(by_day, default=None),
        "historical_unique_overlapping_products": sum(daily_track_counts.values()),
        "track_product_counts": dict(sorted(daily_track_counts.items())),
        "polarization_product_counts": dict(sorted(polarizations.items())),
        "max_single_day_parent_coverage": max(
            (round(area.area / target.area, 6) for area in day_areas), default=0
        ),
        "at_least_one_day_parent_coverage": coverage(day_areas),
        "at_least_two_day_parent_coverage": coverage(two_day_areas),
        "at_least_two_relative_tracks_parent_coverage": coverage(two_track_areas),
        "metadata_response_bytes": {
            "parent": parent_bytes,
            "historical": historical_bytes,
        },
    }


def build():
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(zip(PARENTS, pool.map(summarize, PARENTS.values())))
    return {
        "provider": "NASA ASF DAAC Search API",
        "endpoint": ENDPOINT,
        "interval_utc_inclusive": [START, END],
        "area_basis": "public nominal parent footprint in a local spherical equal-area projection",
        "only_metadata": True,
        "candidate_coverage_measured": False,
        "formal_confirmation_scored": False,
        "parents": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON output")
    args = parser.parse_args()
    report = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
