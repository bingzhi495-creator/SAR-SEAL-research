"""Audit archived West RD alarms near dated public infrastructure catalogue points."""
import argparse
from collections import Counter
from datetime import date, datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import requests
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "range_band_randomized_control"))
from audit import inverse_utm, ordinary, origin, points, read, references


DAYS = ("20200824", "20200910")
RADII = (20, 50, 120, 200)
OFFSETS = {"east": (600, 0), "west": (-600, 0), "north": (0, 600), "south": (0, -600)}
CUTOFFS = ("cal_recall80", "cal_best_f1", "cal_strict")
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
LAYER = ("https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
         "Global_Fixed_Offshore_Infrastructure/FeatureServer/0")
ITEM = "https://www.arcgis.com/sharing/rest/content/items/5333ed7a532b43839b736cb0bb9c63a7"
SOURCE = "https://globalfishingwatch.org/platform-update/explore-global-fishing-watch-data-via-esris-arcgis-online/"


def get(url, params):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    result = response.json()
    if result.get("error"):
        raise ValueError(result["error"])
    return result


def provenance():
    card = get(ITEM, {"f": "json"})
    if card.get("url", "").rstrip("/") != LAYER.rsplit("/", 1)[0] or card.get("access") != "public":
        raise ValueError("The Living Atlas item changed its service or access")
    root = get(LAYER, {"f": "json"})
    return {
        "item": ITEM,
        "feature_layer": LAYER,
        "provider_overview": SOURCE,
        "item_title": card["title"],
        "item_owner": card["owner"],
        "item_modified_utc": datetime.fromtimestamp(card["modified"] / 1000, timezone.utc).isoformat(),
        "service_edit_utc": datetime.fromtimestamp(
            root["editingInfo"]["lastEditDate"] / 1000, timezone.utc).isoformat(),
        "source_product": "GFW Sentinel-1 SAR and Sentinel-2 optical fixed infrastructure via Esri Living Atlas",
    }


def catalogue(product, day):
    search = get(ASF, {"granule_list": product, "output": "geojson"})
    found = [f["geometry"] for f in search["features"] if f["properties"]["fileID"] == product + "-SLC"]
    if len(found) != 1:
        raise ValueError("Expected a unique original SLC product geometry")
    footprint = shape(found[0])
    in_service = (f"structure_start_date <= DATE '{day.isoformat()}'"
                  f" AND structure_end_date >= DATE '{day.isoformat()}'")
    result = get(LAYER + "/query", {
        "f": "json",
        "where": in_service,
        "geometry": ",".join(map(str, footprint.bounds)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "outSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "structure_id,label,label_confidence,structure_start_date,structure_end_date",
        "returnGeometry": "true",
    })
    if result.get("exceededTransferLimit"):
        raise ValueError("Catalogue result exceeded the response limit")
    rows = result["features"]
    selected = []
    for row in rows:
        lon, lat = row["geometry"]["x"], row["geometry"]["y"]
        if footprint.covers(Point(lon, lat)):
            selected.append((row["attributes"], lon, lat))
    if len({attrs["structure_id"] for attrs, _, _ in selected}) != len(selected):
        raise ValueError("Duplicate structure identifiers in the response")
    return len(rows), selected


def mask_query(data, day, grid_origin):
    folder = data / "dense_later_replay" / day
    names = set(read(folder / "grid.json")["files"])
    x0, y0 = grid_origin

    @lru_cache(None)
    def bitmap(name):
        with np.load(ordinary(folder / name), allow_pickle=False) as z:
            return z["offset"], z["domain"]

    def check(xy):
        result = np.zeros(len(xy), bool)
        indices = np.floor((xy - [x0, y0]) / [20, -20]).astype(int)
        for i, (col, row) in enumerate(indices):
            filename = f"{row // 512 * 512}_{col // 512 * 512}.npz"
            if filename in names:
                (r0, c0), mask = bitmap(filename)
                rr, cc = row - r0, col - c0
                result[i] = 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr, cc]
        return result

    return check


def current_calls(data, project, day, cutoffs, mark_scene):
    path = data / "paired_dense_teacher" / f"{day}_calls.npz"
    with np.load(ordinary(path), allow_pickle=False) as z:
        raw = z["ordinary"]
    base_cut = cutoffs["cal_recall80"]
    grid_origin = origin(data, day, raw)
    calls = raw[raw[:, 0] >= base_cut]
    if np.any(np.diff(calls[:, 0]) > 0) or not all(x >= base_cut for x in cutoffs.values()):
        raise ValueError("Archived scores do not contain all three ordered original threshold prefixes")
    coords = points(calls, grid_origin)
    ref = references(project, data, day, grid_origin)["full"]
    positions = inverse_utm(coords)
    marks, merged = mark_scene(ref, [(score, pos, 0) for score, pos in zip(calls[:, 0], positions, strict=True)])
    role = np.array([name for _, name in marks])
    if merged or not np.array_equal(np.array([x for x, _ in marks]), calls[:, 0]):
        raise ValueError("Reassociated rows lost original archive ordering")
    previous = read(PUBLIC / "paired_dense_teacher" / f"scores_{day}.json")["full_supported"]
    if dict(Counter(k for k, _ in ref)) != previous["roles"]:
        raise ValueError("An admitted reference changed relative to the published role count")
    archived = previous["models"]["ordinary"]["locked"]
    for name, cutoff in cutoffs.items():
        expected = archived[name]["breakdown"]
        match = Counter(role[calls[:, 0] >= cutoff])
        if any(archived_count != match[k] for k, archived_count in expected.items()) or sum(
                match.values()) != sum(expected.values()):
            raise ValueError(f"Historical matching changed for {day} {name}")

    with np.load(ordinary(data / "historical_image_repeat" / f"{day}.npz"), allow_pickle=False) as z:
        start, count, _ = z["counts"]
        hist = z["values"][start:start + count]
        np.testing.assert_allclose(z["xy"][start:start + count], coords, rtol=0, atol=1.e-8)
    previous = read(PUBLIC / "historical_image_repeat/results.json")["dates"][day]["gates"]["keep_all"]
    if any(Counter(role)[key] != value for key, value in previous.items() if key != "fn"):
        raise ValueError("Original recall80 reference reassociation differs from historical-image audit")
    repeats = np.isfinite(hist).all(1) & (hist[:, 0] >= 8) & (hist[:, 1] >= 8) & (hist[:, 2] <= 60)
    return calls, coords, role, repeats, grid_origin


def overlap(role, admitted, distance):
    return {f"{radius}_m": dict(Counter(role[admitted & (distance <= radius)])) for radius in RADII}


def date_audit(data, project, day, cutoffs, mark_scene, forward):
    observed_date = date.fromisoformat(f"{day[:4]}-{day[4:6]}-{day[6:]}")
    product = read(project / "later_acquisitions" / day / "reference.json")["product"]
    raw_count, rows = catalogue(product, observed_date)
    high_oil = [(attributes, lon, lat) for attributes, lon, lat in rows
                if attributes["label"] == "oil" and attributes["label_confidence"] == "high"]
    if not high_oil:
        raise ValueError("No date-spanning high-confidence oil records available")
    stations = np.column_stack(forward.transform(*np.asarray([(lon, lat) for _, lon, lat in high_oil]).T))
    epoch = datetime.combine(observed_date, datetime.min.time(), tzinfo=timezone.utc).timestamp() * 1_000
    margin = 90 * 86400 * 1_000
    spans_90 = np.array([attrs["structure_start_date"] <= epoch - margin
                         and attrs["structure_end_date"] >= epoch + margin for attrs, _, _ in high_oil])
    calls, xy, roles, repeats, grid_origin = current_calls(data, project, day, cutoffs, mark_scene)
    observed = mask_query(data, day, grid_origin)
    in_mask = observed(stations)
    if not observed(xy).all():
        raise ValueError("An archived candidate center is outside ordinary scored support")

    groups = Counter(f"{attrs['label']}/{attrs['label_confidence']}" for attrs, _, _ in rows)
    eligibility = {
        "exact_product_footprint": np.ones(len(stations), bool),
        "observed_water_mask": in_mask,
        "at_least_90_days_before_and_after": spans_90,
        "observed_water_and_90_days_before_and_after": in_mask & spans_90,
    }
    trees = {name: cKDTree(stations[mask]) for name, mask in eligibility.items()}
    distance = {name: tree.query(xy)[0] for name, tree in trees.items()}
    shifts = {}
    for name, offset in OFFSETS.items():
        moved = xy + offset
        supported = observed(moved)
        distance_moved = trees["exact_product_footprint"].query(moved)[0]
        shifts[name] = supported, distance_moved
    reports = {}
    for name, threshold in cutoffs.items():
        keep = calls[:, 0] >= threshold
        output = {
            "threshold": threshold,
            "archived_alarm_roles": dict(Counter(roles[keep])),
            "by_eligible_catalogue_points": {
                source: overlap(roles, keep, distance[source]) for source in eligibility},
            "both_historical_peaks_close_and_catalogue_close": overlap(
                roles, keep & repeats, distance["exact_product_footprint"]),
            "unmatched_shift_controls": {},
        }
        for label, (supported, moved) in shifts.items():
            matched = keep & supported & (roles == "unmatched")
            output["unmatched_shift_controls"][label] = {
                "common_supported_unmatched_alarms": int(matched.sum()),
                "proximity_count": {
                    f"{radius}_m": {
                        "original": int((matched & (distance["exact_product_footprint"] <= radius)).sum()),
                        "shifted": int((matched & (moved <= radius)).sum()),
                    } for radius in RADII
                },
            }
        reports[name] = output
    return {
        "catalogue_date_spans_radar_day_inclusive": observed_date.isoformat(),
        "date_spanning_rows_in_product_envelope": raw_count,
        "date_spanning_rows_in_exact_product_footprint_by_label_confidence": dict(groups),
        "high_confidence_oil_counts_by_eligibility": {
            name: int(mask.sum()) for name, mask in eligibility.items()},
        "verified_original_thresholds": reports,
    }


def audit(data, project):
    sys.path[:0] = [str(ordinary(project / "tools_local")), str(ordinary(project))]
    from pyproj import Transformer
    from score_ground import mark_scene

    limits = read(PUBLIC / "paired_dense_teacher/thresholds.json")["locks"]["ordinary"]
    cutoffs = {name: limits[name] for name in CUTOFFS}
    forward = Transformer.from_crs(4326, 32631, always_xy=True)
    return {
        "scope": "All three previously locked ordinary dense RD alerts on the two historical "
                 "full-supported West dates, with original one-to-one roles and searched water masks",
        "relation_to_211_phase_gate_unmatched": "Different archived operating point and mask",
        "catalogue": provenance(),
        "catalogue_locations_are_SAR_Sentinel_2_model_derived": True,
        "catalogue_proximity_establishes_independent_alarm_identity": False,
        "added_or_revised_reference_roles": False,
        "phase_gate_regenerated": False,
        "formal_confirmation_accessed": False,
        "distance_m": {"projection": "WGS84 UTM 31N", "radii": RADII, "shift": 600},
        "history_rule": "Prior GRD images both >= 8 dB and peak separation <= 60 m",
        "by_date": {day: date_audit(data, project, day, cutoffs, mark_scene, forward) for day in DAYS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    report = audit(args.data.absolute(), args.project.absolute())
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (HERE / "catalog_audit.json").write_text(text, encoding="utf-8")
    for day, findings in report["by_date"].items():
        print(day, findings["high_confidence_oil_counts_by_eligibility"],
              findings["verified_original_thresholds"]["cal_recall80"]
              ["by_eligible_catalogue_points"]["observed_water_mask"]["50_m"], flush=True)
