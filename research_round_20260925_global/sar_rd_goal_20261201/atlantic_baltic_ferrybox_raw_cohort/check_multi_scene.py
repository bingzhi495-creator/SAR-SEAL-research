"""Screen alternative real Sentinel-1 dates against complete public monthly FerryBox files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import requests
from shapely import intersects_xy, make_valid
from shapely.geometry import Polygon, Point
from shapely.ops import transform, unary_union

PUBLIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PUBLIC / "baltic_5996_cmems_ferrybox"))
from read_cmems_ferrybox import VARIABLES, epoch, fetch, load_file

ROOT = "https://stac.marine.copernicus.eu/metadata/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
REGIONS = {
    "BAL": "INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032",
    "NWS": "INSITU_NWS_PHYBGCWAV_DISCRETE_MYNRT_013_036",
}
TARGETS = {"44A7": ("BAL", "VV"), "D3C7": ("NWS", "VH")}
WINDOWS = (0, 30, 60, 180)


def public_clock(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def parents(cache):
    catalogue = {}
    for i in range(15):
        catalogue.update(json.loads((cache / f"cmr{i}.json").read_bytes()))
    return {
        name.rsplit("_", 1)[1]: (name, Polygon(entry["points"][0]))
        for name, entry in catalogue.items()
        if name.rsplit("_", 1)[1] in TARGETS
    }


def monthly_inventory(region, month):
    product_url = ROOT + REGIONS[region] + "/"
    body, product_meta = fetch(product_url + "product.stac.json", 125_000)
    path = next(
        link["href"] for link in json.loads(body)["links"]
        if link.get("rel") == "item" and "--ext--monthly/" in link["href"]
    )
    metadata_url = product_url + path
    body, dataset_meta = fetch(metadata_url, 140_000)
    base, folder = json.loads(body)["assets"]["native"]["href"].split("/native/", 1)
    prefix = f"native/{folder}/FB/{month}/"
    filters = {"list-type": 2, "prefix": prefix, "max-keys": 1000}
    body, index_meta = fetch(base, 100_000, filters)
    index = ET.fromstring(body)
    if index.findtext("{*}IsTruncated") != "false":
        raise ValueError("Monthly index incomplete")
    entries = [
        (node.findtext("{*}Key"), int(node.findtext("{*}Size")))
        for node in index.findall("{*}Contents")
        if node.findtext("{*}Key").endswith(".nc")
    ]
    return base, entries, {
        "product_url": product_url + "product.stac.json",
        "dataset_url": metadata_url,
        "product": product_meta, "dataset": dataset_meta,
        "index": index_meta, "index_url": base, "index_filters": filters,
    }


def burst_archive(name, start, stop, area, polar):
    orbit, take = name.split("_")[7:9]
    w, s, e, n = area.bounds
    params = {
        "collection_concept_id": "C2709161906-ASF",
        "page_size": 200,
        "granule_ur": f"S1*_{polar}_*-BURST",
        "options[granule_ur][pattern]": "true",
        "temporal": ",".join(
            value.isoformat().replace("+00:00", "Z")
            for value in (start - timedelta(seconds=3), stop + timedelta(seconds=3))
        ),
        "bounding_box": ",".join(str(v) for v in (w - 1.8, s - 1.2, e + 1.8, n + 1.2)),
    }
    with requests.get(
        CMR, params=params, auth=lambda req: req, timeout=22, stream=True
    ) as response:
        response.raise_for_status()
        body = response.raw.read(550_001, decode_content=True)
        hits = int(response.headers["CMR-Hits"])
    if len(body) > 550_000:
        raise ValueError("CMR burst response exceeded budget")
    rows = json.loads(body)["feed"]["entry"]
    if len(rows) != hits:
        raise ValueError("CMR burst list was paginated")
    entries = {}
    for row in rows:
        if not any(f"_{orbit}_{take}_" in link.get("href", "") for link in row.get("links", [])):
            continue
        rings = []
        for group in row.get("polygons", []):
            for ring in group:
                numbers = [float(p) for p in ring.split()]
                rings.append(make_valid(Polygon(zip(numbers[1::2], numbers[::2]))))
        if not rings:
            continue
        shape = unary_union(rings)
        a = public_clock(row["time_start"]).timestamp()
        b = public_clock(row["time_end"]).timestamp()
        entries[(a, b, shape.wkb)] = (shape, row["title"])
    return [(a, b, shape, title) for (a, b, _), (shape, title) in entries.items()], {
        "api": CMR, "query": params, "all_rows_returned": hits,
        "distinct_same_orbit_datatake_bursts": len(entries),
    }


def clock_distance(time, start, stop):
    return np.maximum(0, np.maximum(start - time, time - stop))


def nearest_km(geometry, lon, lat):
    scale_lon = 111.32 * np.cos(np.radians(geometry.centroid.y))
    metric = transform(lambda x, y: (float(x) * scale_lon, float(y) * 111.32), geometry)
    return min(
        (float(metric.distance(Point(float(x) * scale_lon, float(y) * 111.32)))
         for x, y in zip(lon, lat)),
        default=None,
    )



def measured_44a7_groups(burst_rows, indices, ok, time, lon, lat):
    reference = PUBLIC / "denmark_public_burst_geometry" / "timing_20241026.json"
    audited = json.loads(reference.read_bytes())["groups"]
    receipts = []
    signed_match_offsets = []
    for group in audited:
        relative = int(group["relative_burst_id"])
        matched = [
            shape for _, _, shape, title in burst_rows
            if title.split("_")[1:3] == [f"{relative:06d}", group["swath"]]
            and title.split("-BURST")[0].split("_")[-1]
            == group["slc_parent"].split(".SAFE")[0].rsplit("_", 1)[-1]
        ]
        if len(matched) != 1:
            raise ValueError("Published measured group did not uniquely match an ASF burst")
        footprint = matched[0]
        lo = public_clock(group["first_utc"]).timestamp()
        hi = public_clock(group["last_utc"]).timestamp()
        mid = (lo + hi) / 2
        timing = clock_distance(time, lo, hi)
        plausible = np.flatnonzero(ok & (timing <= 300))
        spatial = intersects_xy(footprint, lon[plausible], lat[plausible])
        observed_ids = plausible[spatial]
        signed_match_offsets.extend((time[observed_ids] - mid).tolist())
        valid_brackets = []
        for index in np.unique(indices[plausible]):
            subset = plausible[indices[plausible] == index]
            earlier = subset[time[subset] < mid]
            later = subset[time[subset] > mid]
            if earlier.size == 0 or later.size == 0:
                continue
            before = earlier[time[earlier].argmax()]
            after = later[time[later].argmin()]
            t0, t1 = time[before], time[after]
            # A conflicting same-clock location cannot produce a unique interpolated reference.
            if any(
                len(set(zip(lon[subset[time[subset] == ti]], lat[subset[time[subset] == ti]]))) > 1
                for ti in (t0, t1)
            ):
                continue
            mix = (mid - t0) / (t1 - t0)
            x = lon[before] + mix * (lon[after] - lon[before])
            y = lat[before] + mix * (lat[after] - lat[before])
            distance_m = 111_320 * np.hypot(
                (lon[after] - lon[before]) * np.cos(np.radians(y)), lat[after] - lat[before]
            )
            if distance_m / (t1 - t0) <= 25 and footprint.covers(Point(x, y)):
                valid_brackets.append(float(max(mid - t0, t1 - mid)))
        receipts.append({
            "group": group["index"],
            "first_last_measured_packet_utc": [group["first_utc"], group["last_utc"]],
            "burst_ref": relative,
            "direct_good_qc_in_footprint_by_padding_seconds": {
                str(w): int((timing[observed_ids] <= w).sum()) for w in (*WINDOWS, 300)
            },
            "nearest_direct_good_qc_point_offset_seconds": (
                float(timing[observed_ids].min()) if observed_ids.size else None
            ),
            "interpolated_file_counts_by_each_side_seconds": {
                str(w): sum(b <= w for b in valid_brackets) for w in (30, 60, 120, 180, 300)
            },
        })
    return {
        "absolute_maximum_bracket_leg_speed_m_per_s": 25,
        "all_7_measured_groups": receipts,
        "min_abs_direct_offset_from_measured_group_midpoint": (
            min(abs(v) for v in signed_match_offsets) if signed_match_offsets else None
        ),
    }


def analyze(name, geometry, polar, downloaded):
    begin, end = [
        datetime.strptime(v, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        for v in name.split("_")[5:7]
    ]
    burst_rows, burst_receipt = burst_archive(name, begin, end, geometry, polar)
    values = {
        v: np.concatenate([data[v] for data, _ in downloaded]) for v in VARIABLES
    }
    file_group = np.repeat(
        np.arange(len(downloaded)), [len(cols["TIME"]) for cols, _ in downloaded]
    )
    time = np.round(values["TIME"] * 86_400 + epoch, 6)
    lat, lon = values["LATITUDE"], values["LONGITUDE"]
    valid = np.isfinite(time) & np.isfinite(lon) & np.isfinite(lat)
    valid &= (np.abs(lon) <= 180) & (np.abs(lat) <= 90)
    ok = valid & np.isin(values["POSITION_QC"], (1, 2)) & np.isin(values["TIME_QC"], (1, 2))
    day_start = begin.replace(hour=0, minute=0, second=0).timestamp()
    day = valid & (time >= day_start) & (time < day_start + 86_400)
    pad = clock_distance(time, begin.timestamp(), end.timestamp())
    inside_parent = valid & intersects_xy(geometry, lon, lat)
    burst_union = unary_union([shape for _, _, shape, _ in burst_rows]) if burst_rows else None
    in_bursts = valid & intersects_xy(burst_union, lon, lat) if burst_rows else None
    coincident = np.full(len(time), False)
    for a, b, shape, _ in burst_rows:
        exact_idx = np.flatnonzero(ok & (time >= a) & (time <= b))
        coincident[exact_idx] |= intersects_xy(shape, lon[exact_idx], lat[exact_idx])

    def counts(subset):
        return {"observations": int(subset.sum()), "file_count": int(np.unique(file_group[subset]).size)}

    near = ok & (pad <= 180)
    guard = inside_parent & day & ok
    return {
        "product": name, "nominal_product_window": [begin.isoformat(), end.isoformat()],
        "burst_query": burst_receipt, "month_valid": counts(valid), "target_day_valid": counts(day),
        "measured_groups_44A7": (
            measured_44a7_groups(burst_rows, file_group, ok, time, lon, lat)
            if name.endswith("_44A7") else None
        ),
        "target_day_good_QC": counts(day & ok), "parent_ever_in_month_good_QC": counts(ok & inside_parent),
        "parent_in_target_day_good_QC": counts(guard),
        "parent_best_in_day_good_QC_seconds": float(pad[guard].min()) if guard.any() else None,
        "parent_nearest_in_padded_180s_good_QC_km": nearest_km(geometry, lon[near], lat[near]),
        "burst_nearest_in_padded_180s_good_QC_km": (
            nearest_km(burst_union, lon[near], lat[near]) if burst_rows else None
        ),
        "burst_good_QC_observations_same_catalogue_time_and_geometry": (
            counts(coincident) if burst_rows else None
        ),
        "cutoffs": [
            {
                "seconds_padding": padding,
                "archive_valid": counts(valid & (pad <= padding)),
                "archive_good_QC": counts(ok & (pad <= padding)),
                "parent_good_QC": counts(ok & inside_parent & (pad <= padding)),
                "burst_union_good_QC": counts(ok & in_bursts & (pad <= padding)) if burst_rows else None,
            }
            for padding in WINDOWS
        ],
    }


def main(cache, only=None):
    candidates = parents(cache)
    if candidates.keys() != TARGETS.keys():
        raise ValueError("Ordinary roster is missing a target RAW product")
    if only:
        candidates = {only: candidates[only]}
    inventory = {
        name: monthly_inventory(TARGETS[name][0], product.split("_")[5][:6])
        for name, (product, geometry) in candidates.items()
    }
    total_bytes = sum(size for _, entries, _ in inventory.values() for _, size in entries)
    if total_bytes > 9_200_000:
        raise ValueError("Two full monthly archives exceed the bounded source-byte budget")
    result = {}
    for key, (product, geometry) in candidates.items():
        bucket, entries, sources = inventory[key]
        with ThreadPoolExecutor(max_workers=5) as pool:
            reports = list(pool.map(partial(load_file, bucket), entries))
        result[key] = {
            "files": len(entries), "netcdf_bytes": sum(size for _, size in entries),
            "netcdf_file_sha256": [meta["sha256"] for _, meta in reports],
            "archive_sources": sources,
            **analyze(product, geometry, TARGETS[key][1], reports),
        }
    return {"all_inventory_bytes": total_bytes, "case_results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--only", choices=sorted(TARGETS))
    args = parser.parse_args()
    result = main(args.cache, args.only)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
