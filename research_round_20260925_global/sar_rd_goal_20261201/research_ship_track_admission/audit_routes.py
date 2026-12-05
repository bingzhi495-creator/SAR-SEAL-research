"""Audit public scientific cruise routes against the fixed Sentinel-1 L0 roster."""
from argparse import ArgumentParser
from calendar import month_name
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import requests
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sarfish_holdout_honduras_reference"))
from probe import parse, registry, utc


ROUTES = ("https://services2.arcgis.com/C8EMgrsFcRFL6LrL/arcgis/rest/services/"
          "OER_Cruise_Tracklines/FeatureServer/0/query")
MONTH = {name.lower(): index for index, name in enumerate(month_name) if index}
MONTHS = "|".join(MONTH)
DATES = re.compile(rf"({MONTHS})\s*(\d{{1,2}})\s*[-\u2013\u2014]\s*(?:({MONTHS})\s*)?"
                   rf"(\d{{1,2}})\s*,?\s*(20\d{{2}})?", re.IGNORECASE)
M2_PUBLIC_ENVELOPES = {
    "piedras_blancas": (-121.58, 35.55, -120.99, 35.86),
    "campus_point": (-120.17, 34.25, -119.67, 34.54),
    "south_la_jolla": (-117.61, 32.62, -117.1, 33.02),
}


def query(**params):
    with requests.get(ROUTES, params={"f": "json", **params}, auth=lambda request: request,
                      timeout=(6, 18), stream=True,
                      headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        body = response.raw.read(80_001, decode_content=True)
    if len(body) > 80_000:
        raise ValueError("NOAA catalogue response exceeded its bound")
    payload = json.loads(body)
    if "error" in payload or payload.get("exceededTransferLimit"):
        raise ValueError("Incomplete NOAA catalogue response")
    return payload, {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def cruise_dates(feature):
    match = DATES.fullmatch((feature["Cruise_Dates"] or "").strip().replace(".", ""))
    if match is None:
        raise ValueError("Unrecognized explicit cruise date format")
    lower, day_start, upper, day_end, year = match.groups()
    lower = MONTH[lower.lower()]
    upper = MONTH[upper.lower()] if upper else lower
    chosen_year = int(year or feature["Year"])
    first = date(chosen_year - (lower > upper), lower, int(day_start))
    last = date(chosen_year, upper, int(day_end))
    return first, last, year is None


def spatial(cruise_ids, bounds):
    coordinates = ",".join(f"{value:.8f}" for value in bounds)
    ids = ",".join(str(value) for value in sorted(cruise_ids))
    where = f"OBJECTID IN ({ids})"
    payload, receipt = query(where=where, geometry=coordinates, geometryType="esriGeometryEnvelope",
                             spatialRel="esriSpatialRelIntersects", inSR=4326, returnIdsOnly="true")
    matches = payload["objectIds"]
    if not isinstance(matches, list) or not set(matches).issubset(cruise_ids):
        raise ValueError("NOAA returned an invalid spatial subset")
    return len(matches), receipt


def audit(cache):
    products = registry(cache)
    where = "Year>=2019 AND Year<=2025"
    count, count_receipt = query(where=where, returnCountOnly="true")
    data, dates_receipt = query(where=where, outFields="OBJECTID,CruiseID,Year,Cruise_Dates",
                                returnGeometry="false")
    features = [item["attributes"] for item in data["features"]]
    if len(features) != count["count"] or len({item["OBJECTID"] for item in features}) != len(features):
        raise ValueError("NOAA route count is inconsistent")
    candidate_by_scene = defaultdict(set)
    omitted_year = []
    mismatched_year = []
    for feature in features:
        first, last, missing = cruise_dates(feature)
        if missing:
            omitted_year.append(feature["OBJECTID"])
        if first.year != feature["Year"]:
            mismatched_year.append(feature["OBJECTID"])
        for product in products:
            radar_date = utc(parse(product)[1]).date()
            if first <= radar_date <= last:
                candidate_by_scene[product].add(feature["OBJECTID"])
    control, control_receipt = spatial({161}, (-82.0, 20.0, -60.0, 45.0))
    if control != 1:
        raise ValueError("NOAA positive spatial control is unavailable")
    scene_names = sorted(candidate_by_scene)
    with ThreadPoolExecutor(max_workers=7) as executor:
        spatial_results = list(executor.map(
            lambda name: spatial(candidate_by_scene[name], products[name].bounds), scene_names))
    spatial_hits = {name: result[0] for name, result in zip(scene_names, spatial_results) if result[0]}
    return {
        "l0_parents": len(products), "noaa_routes": len(features),
        "noaa_date_pairs": sum(map(len, candidate_by_scene.values())),
        "noaa_date_scenes": len(scene_names),
        "noaa_date_routes": len(set.union(*candidate_by_scene.values())),
        "noaa_spatial_candidates": spatial_hits, "noaa_spatial_query_count": len(spatial_results),
        "noaa_positive_spatial_control": control, "year_from_catalogue_route_ids": omitted_year,
        "catalogue_year_disagreement_route_ids": mismatched_year,
        "source_receipts": {"route_count": count_receipt, "route_dates": dates_receipt,
                            "positive_spatial_control": control_receipt,
                            "spatial_total_bytes": sum(receipt["bytes"] for _, receipt in spatial_results),
                            "spatial_ordered_body_summary_sha256": sha256(
                                "\n".join(receipt["sha256"] for _, receipt in spatial_results).encode()).hexdigest()},
        "california_public_range_envelopes": M2_PUBLIC_ENVELOPES,
        "california_envelope_spatial_matches": {
            name: sum(geometry.intersects(box(*bounds)) for geometry in products.values())
            for name, bounds in M2_PUBLIC_ENVELOPES.items()
        },
        "reference_labels": None, "formal_search_area_km2": None, "formal_scores": None,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    payload = audit(arguments.catalogue_cache)
    arguments.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
