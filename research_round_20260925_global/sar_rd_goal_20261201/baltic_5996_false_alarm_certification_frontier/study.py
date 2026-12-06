"""Upper exposure bounds for 5996. Source reads are public geometry and ordinary aggregate receipts."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import requests
from scipy.optimize import brentq
from scipy.stats import chi2, poisson
import shapely
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
POLISH_REGISTRY = "https://geo.vliz.be/geoserver/MarineRegions/ows"
CMR_PARAMS = {"collection_concept_id": "C2709161906-ASF", "temporal": "2025-07-24T04:59:50Z,2025-07-24T05:00:36Z",
              "page_size": 150, "bounding_box": "14,53,22,57"}
WFS_PARAMS = {"service": "WFS", "version": "1.0.0", "request": "GetFeature", "typeName": "MarineRegions:eez",
              "outputFormat": "application/json", "CQL_FILTER": "mrgid=5687"}
OLD = (25, 31)
SCOPE = (17.13, 54.83, 18.55, 55.50)
STEP = 500
CELL_KM2 = STEP ** 2 / 1e6


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def get(url, params, limit):
    with requests.get(url, params=params, timeout=(8, 16), stream=True,
                      auth=lambda request: request) as result:
        result.raise_for_status()
        raw = result.raw.read(limit + 1, decode_content=True)
        if len(raw) > limit:
            raise ValueError(f"Metadata limit exceeded for {url}")
        return json.loads(raw), {"url": result.request.url, "status": result.status_code,
                                 "bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def equal_area(lon, lat, z=None):
    """Same WGS84 cylindrical equal-area convention as the source 500 m plans."""
    a = 6378137.0
    e2 = 0.0066943799901413165
    e = np.sqrt(e2)
    k = np.cos(np.pi / 6) / np.sqrt(1 - e2 / 4)
    s = np.sin(np.deg2rad(lat))
    q = (1 - e2) * (s / (1 - e2 * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))
    return a * k * np.deg2rad(lon), a * q / (2 * k)


def candidate_grid(geometry):
    """Build a ceiling using entirely contained equal-area cells, as used by the scan."""
    if geometry.is_empty:
        return set()
    metric = transform(equal_area, shapely.segmentize(geometry, .01))
    x0, y0, x1, y1 = metric.bounds
    xx, yy = np.meshgrid(np.arange(np.floor(x0 / STEP), np.ceil(x1 / STEP), dtype=int),
                         np.arange(np.floor(y0 / STEP), np.ceil(y1 / STEP), dtype=int))
    i, j = xx.ravel(), yy.ravel()
    x, y = i * STEP, j * STEP
    cells = shapely.box(x, y, x + STEP, y + STEP)
    shapely.prepare(metric)
    mask = shapely.covers(metric, cells)
    return set(zip(i[mask], j[mask]))


def catalog_polygons(doc, records):
    entries = doc["feed"]["entry"]
    result = {}
    for key, record in records.items():
        row, = [item for item in entries if item["title"] == record["slc_burst"]]
        polygons = []
        for item in row["polygons"]:
            for polygon in item:
                lat_lon = np.fromstring(polygon, sep=" ").reshape(-1, 2)
                polygons.append(shapely.make_valid(Polygon(lat_lon[:, ::-1])))
        result[key] = unary_union(polygons)
    return result


def ceiling(grids, observed_areas, need):
    joined_old = grids[OLD[0]] | grids[OLD[1]]
    prior = sum(observed_areas.values())
    assert len(joined_old) * CELL_KM2 >= prior
    assert all(len(grids[group]) * CELL_KM2 >= observed_areas[group] for group in OLD)
    available = tuple(key for key, cells in grids.items() if key not in OLD and cells)

    def total_upper(additions):
        additions_grid = set().union(*(grids[group] for group in additions))
        new_ceiling = len(additions_grid) * CELL_KM2
        combined_ceiling = len(additions_grid | joined_old) * CELL_KM2
        return min(prior + new_ceiling, combined_ceiling)

    by_size = []
    for count in range(0, len(available) + 1):
        best_area = -1
        best_groups = ()
        for additions in combinations(available, count):
            area = total_upper(additions)
            if area > best_area:
                best_area, best_groups = area, additions
        by_size.append({"extra_groups": count, "upper_total_km2": best_area, "group_example": list(best_groups)})
    min_groups = [next((row["extra_groups"] for row in by_size if row["upper_total_km2"] >= target), None)
                  for target in need]
    return {"nominal_cells_per_group": {str(group): len(cells) for group, cells in grids.items()},
            "optimistic_area_frontier": by_size,
            "minimum_extra_groups_if_no_new_false_alarms_by_k": min_groups}


def poisson_needed(max_count):
    means = [chi2.ppf(.95, (k + 1) * 2) / 2 for k in range(max_count + 1)]
    for k, value in enumerate(means):
        alternate = brentq(lambda mean: poisson.cdf(k, mean) - .05, 1.e-8, 100)
        assert abs(alternate - value) < 1.e-8
    return [value * 1000 for value in means]


def run(ocean_path):
    old, old_hash = load(BASE / "baltic_rf_free_coverage" / "coverage.json")
    blind, blind_hash = load(BASE / "baltic_5996_two_group_blind" / "blind_receipt.json")
    reference, reference_hash = load(BASE / "baltic_5996_two_group_blind" / "reference_receipt.json")
    assert reference["blind_receipt_sha256"] == blind_hash
    assert reference["formal_engineering_metrics"] is None
    assert reference["complete_concurrent_independent_ship_inventory"] is None
    assert blind["external_coverage_conditionally_calibrated_only"]
    ocean, ocean_hash = load(ocean_path)
    assert ocean["properties"]["status"] == "nominal only"
    marine = shape(ocean["geometry"])
    with ThreadPoolExecutor(2) as pool:
        cmr_job = pool.submit(get, CMR, CMR_PARAMS, 550000)
        wfs_job = pool.submit(get, POLISH_REGISTRY, WFS_PARAMS, 800000)
        cmr, cmr_access = cmr_job.result()
        wfs, ee_access = wfs_job.result()
    polish_row, = wfs["features"]
    polish = shapely.make_valid(shape(polish_row["geometry"]))
    records = {item["group"]: item for item in old["groups"] if item["swath"] == "IW3"
               and item["shape"] == [1410, 19722] and item["catalog_match_basis"].startswith("exact")}
    definitions = {
        "unchanged_plan_asf_and_box_only": box(*SCOPE),
        "unchanged_plan_box_with_nominal_marine_mask": marine.intersection(box(*SCOPE)),
        "all_polish_marine_geometry": marine.intersection(polish),
        "all_nominal_marine_geometry": marine,
    }
    polygons = catalog_polygons(cmr, records)
    areas = {group: blind["groups"][str(group)]["actual_conditional_survey_km2"] for group in OLD}
    alarm_arms = [blind["groups"][str(group)]["ten_db_alarms"] for group in OLD]
    assert all(a == b for a, b in alarm_arms)
    alarms = sum(row[0] for row in alarm_arms)
    assert alarms == 6 and reference["groups"]["31"]["fixed_near_alarm_by_tx"]["500"] == [2, 2]
    initial = sum(areas.values())
    need = poisson_needed(alarms)
    frontier = {name: ceiling({key: candidate_grid(polygon.intersection(domain))
                              for key, polygon in polygons.items()}, areas, need)
                for name, domain in definitions.items()}
    return {"sources": {"old_ordinary_coverage_sha256": old_hash, "old_ordinary_blind_sha256": blind_hash,
                        "old_ordinary_reference_sha256": reference_hash, "old_nominal_ocean_geometry_sha256": ocean_hash,
                        "asf_granule_geometry": cmr_access, "marine_regions_eez": ee_access},
            "conditional_scan_km2": initial, "conditional_scan_km2_by_group": areas,
            "alarm_counts_each_tx_clock_by_group": dict(zip(OLD, alarm_arms)),
            "unresolved_alarm_count": alarms,
            "confirmed_false_alarm_count": None,
            "conditional_only": True, "assumption_on_added_alarms": "zero_additional_false_alarms",
            "exposure_required": [
                {"maximum_count_k": k, "necessary_km2": round(area, 6),
                 "gap_km2": round(max(0, area - initial), 6),
                 "rate_upper_current_per_1000_km2": round(area / initial, 7),
                 "old_alarms_that_must_be_true_for_this_k": alarms - k}
                for k, area in enumerate(need)],
            "frontier": frontier, "formal_qualified_area_km2": 0,
            "whole_area_ship_inventory": None, "waveform_bytes_read": 0,
            "annotation_or_alarm_positions_read": False}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_nominal_ocean_geometry", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    output = run(args.ordinary_nominal_ocean_geometry)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf8")
