"""Read all public monthly FerryBox files and screen anonymous observations for native IW3 groups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import requests
from shapely import intersects_xy
from shapely.geometry import Point, Polygon
from shapely.ops import transform

GROUPS = {25: "G3621647798-ASF", 31: "G3621643842-ASF"}
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
STAC = (
    "https://stac.marine.copernicus.eu/metadata/INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032/"
    "cmems_obs-ins_bal_phybgcwav_mynrt_na_irr_202311--ext--monthly/dataset.stac.json"
)
VARIABLES = ("TIME", "LATITUDE", "LONGITUDE", "TIME_QC", "POSITION_QC")
epoch = datetime(1950, 1, 1, tzinfo=timezone.utc).timestamp()
day_start = datetime(2025, 7, 24, tzinfo=timezone.utc).timestamp()
day_end = day_start + 86_400
AIRTIME_RECEIPT = "baltic_5996_whole_water_steering/audit.json"
MAX_FILE_BYTES = 1_100_000
MAX_ALL_FILES_BYTES = 7_500_000
WINDOWS = (0, 30, 60, 180)


def fetch(url, cap, params=None):
    with requests.get(url, params=params, timeout=24, stream=True, auth=lambda req: req) as response:
        response.raise_for_status()
        body = response.raw.read(cap + 1, decode_content=True)
        status = response.status_code
    if len(body) > cap:
        raise ValueError(f"Byte bound exceeded for {url}")
    return body, {"status": status, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}


def sender_geometry(group):
    code, concept = group
    body, meta = fetch(CMR, 180_000, {"concept_id": concept})
    items = json.loads(body)["items"]
    assert len(items) == 1 and items[0]["meta"]["concept-id"] == concept
    points = items[0]["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
    geom = Polygon(
        [(p["Longitude"], p["Latitude"]) for p in points["GPolygons"][0]["Boundary"]["Points"]]
    )
    return code, (geom, {"concept_id": concept, **meta})


def monthly_entries():
    stac_body, stac_meta = fetch(STAC, 115_000)
    base_url = json.loads(stac_body)["assets"]["native"]["href"]
    bucket, object_dir = base_url.split("/native/", 1)
    prefix = "native/" + object_dir + "/FB/202507/"
    query = {"list-type": 2, "prefix": prefix, "max-keys": 1000}
    body, meta = fetch(bucket, 120_000, query)
    root = ET.fromstring(body)
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete public monthly list")
    entries = [
        (el.findtext("{*}Key"), int(el.findtext("{*}Size")))
        for el in root.findall("{*}Contents")
        if el.findtext("{*}Key").endswith(".nc")
    ]
    if sum(size for _, size in entries) > MAX_ALL_FILES_BYTES or not entries:
        raise ValueError("Unexpected size or empty NetCDF inventory")
    return bucket, entries, {"stac": stac_meta, "monthly_index": {"bucket": bucket, **query, **meta}}


def decode_netcdf(body):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".nc") as temporary:
        temporary.write(body)
        path = Path(temporary.name)
    try:
        command = ["h5dump", "-y", "-m", "%.17g"]
        for variable in VARIABLES:
            command.extend(["-d", variable])
        text = subprocess.run(
            command + [str(path)], check=True, capture_output=True, text=True, timeout=30
        ).stdout
    finally:
        path.unlink()
    if not re.search(r"days since 1950-01-01", text, re.IGNORECASE):
        raise ValueError("Unexpected time origin in public NetCDF")
    arrays = {}
    for name in VARIABLES:
        header = text.index(f'DATASET "{name}"')
        parsed = re.search(r"\bDATA\s*\{([^}]+)\}", text[header:])
        arrays[name] = np.fromstring(parsed[1].replace("\n", " "), sep=",")
    if len({len(a) for a in arrays.values()}) != 1:
        raise ValueError("Time, position and quality arrays have different lengths")
    return arrays


def load_file(bucket, entry):
    key, size = entry
    if size > MAX_FILE_BYTES:
        raise ValueError("FerryBox monthly file larger than planned")
    body, source = fetch(f"{bucket}/{key}", size)
    if len(body) != size or not body.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError("Received data did not match archived file size or format")
    values = decode_netcdf(body)
    return values, source


def epoch_utc(timestamp):
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()


def summarize_all(output, raw_clock, footprints):
    combined = {variable: np.concatenate([vals[variable] for vals, _ in output]) for variable in VARIABLES}
    indices = np.repeat(np.arange(len(output)), [len(vals["TIME"]) for vals, _ in output])
    time = np.round(combined["TIME"] * 86_400 + epoch, 6)
    lon = combined["LONGITUDE"]
    lat = combined["LATITUDE"]
    valid = np.isfinite(time) & np.isfinite(lon) & np.isfinite(lat)
    valid &= (np.abs(lon) <= 180) & (np.abs(lat) <= 90)
    good = valid & np.isin(combined["TIME_QC"], (1, 2)) & np.isin(combined["POSITION_QC"], (1, 2))
    day = valid & (time >= day_start) & (time < day_end)

    def count(bits):
        return {"rows": int(bits.sum()), "archive_file_count": len(set(indices[bits].tolist()))}

    result = {}
    for g, (polygon, meta) in footprints.items():
        start, stop = (epoch_utc(clock) for clock in raw_clock[str(g)]["first_last_header_utc"])
        delta = np.maximum(np.maximum(start - time, time - stop), 0)
        geographically_inside = valid & intersects_xy(polygon, lon, lat)
        same_day_inside = day & geographically_inside
        rows_inside = [
            {"window_padding_s": amount,
             "global_day_valid": count(day & (delta <= amount)),
             "raw_nominal_extent_valid": count(same_day_inside & (delta <= amount)),
             "raw_nominal_extent_good_qc": count(same_day_inside & good & (delta <= amount))}
            for amount in WINDOWS
        ]
        guarded = day & geographically_inside & good
        within_three_minutes = day & good & (delta <= 180)
        scale_lon = 111_320 * np.cos(np.radians(polygon.centroid.y))
        scale_lat = 111_320
        metric = transform(lambda x, y: (x * scale_lon, y * scale_lat), polygon)
        closest = min(
            (metric.distance(Point(x * scale_lon, y * scale_lat)) / 1000
             for x, y in zip(lon[within_three_minutes], lat[within_three_minutes])),
            default=None,
        )
        result[str(g)] = {
            "first_last_packet_utc": raw_clock[str(g)]["first_last_header_utc"],
            "monthly_in_polygon": count(geographically_inside),
            "whole_target_day_in_polygon": count(same_day_inside),
            "whole_target_day_in_polygon_good_qc": count(guarded),
            "best_time_offset_seconds_for_same_day_in_polygon_good_qc": (
                float(delta[guarded].min()) if guarded.any() else None
            ),
            "nearest_good_position_km_to_polygon_in_padded_180s_window": closest,
            "windows": rows_inside,
            "scientific_burst_metadata": meta,
        }
    return {
        "reports_in_month_read": count(valid),
        "reports_in_target_day_read": count(day),
        "reports_good_time_and_position_qc_in_target_day": count(day & good),
        "groups": result,
    }


def main(project_public):
    raw_clock = json.loads((project_public / AIRTIME_RECEIPT).read_bytes())["group_results"]
    bucket, files, urls = monthly_entries()
    with ThreadPoolExecutor(max_workers=2) as pool:
        decoded = list(pool.map(lambda entry: load_file(bucket, entry), files))
    result = summarize_all(decoded, raw_clock, dict(map(sender_geometry, GROUPS.items())))
    return {
        "source": STAC,
        "public_in_situ_product": "INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032",
        "archive_month": "2025-07",
        "full_monthly_FB_file_count": len(files),
        "full_monthly_FB_netcdf_bytes": sum(size for _, size in files),
        "files_meter_read_without_identities": [meta for _, meta in decoded],
        "source_receipts": urls,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(main(args.public), indent=2, sort_keys=True) + "\n", encoding="utf-8")
