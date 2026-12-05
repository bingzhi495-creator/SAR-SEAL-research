"""Screen public NOAA USV tracks and EU HFR current grids against verified IW metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from urllib.parse import quote

import requests
from shapely.geometry import Point, Polygon, box


COORD_COLUMNS = "datasetID,minLongitude,maxLongitude,minLatitude,maxLatitude,minTime,maxTime"
HFR = "https://erddap.hfrnode.eu/erddap"
NOAA = {
    "AOML": "https://erddap.aoml.noaa.gov/hdb/erddap",
    "PMEL": "https://data.pmel.noaa.gov/pmel/erddap",
}
CONTROLS = {
    "AOML": ("saildrones_2023", "2023-09-01T12:00:00Z", "2023-09-01T12:04:00Z"),
    "PMEL": ("sd1052_tpos_2022", "2022-08-29T10:42:00Z", "2022-08-29T10:46:00Z"),
}
BODY_CAP = 112_000
CURRENT_FIELDS = ("EWCT", "NSCT", "QCflag")


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def iso(moment):
    return moment.isoformat().replace("+00:00", "Z")


def read_public(url):
    with requests.Session() as session:
        session.auth = lambda request: request  # Suppress any local .netrc lookup.
        with session.get(url, stream=True, timeout=26) as response:
            body = response.raw.read(BODY_CAP + 1, decode_content=True)
            record = {
                "query": url,
                "http_status": response.status_code,
                "decoded_body_bytes": min(len(body), BODY_CAP + 1),
            }
            if len(body) > BODY_CAP:
                return b"", record | {"truncated": True}
            return body, record | {"decoded_body_sha256": hashlib.sha256(body).hexdigest()}


def csv_table(body):
    header, _units, *rows = csv.reader(io.StringIO(body.decode("utf-8-sig")))
    return [dict(zip(header, row)) for row in rows if row]


def load_metadata(cache):
    files = sorted(cache.glob("cmr[0-9]*.json"))
    cdse_file = cache / "cdse_20250331T094256.json"
    parent_polygons = {}
    digests = {}
    for path in files:
        raw = path.read_bytes()
        digests[path.name] = hashlib.sha256(raw).hexdigest()
        for parent, evidence in json.loads(raw).items():
            if parent in parent_polygons:
                raise ValueError(f"Duplicate validated parent {parent}")
            parent_polygons[parent] = evidence["points"][0]
    cdse_raw = cdse_file.read_bytes()
    digests[cdse_file.name] = hashlib.sha256(cdse_raw).hexdigest()
    for product in json.loads(cdse_raw)["value"]:
        parent_polygons[product["Name"].removesuffix(".SAFE")] = product["GeoFootprint"]["coordinates"][0]
    if len(parent_polygons) != 145:
        raise ValueError("Expected the frozen scope of 145 ordinary published parent metadata records")
    acquisitions = {}
    for parent, coordinates in parent_polygons.items():
        times = re.search(r"_(\d{8}T\d{6})_(\d{8}T\d{6})_", parent).groups()
        start, stop = [datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for value in times]
        area = Polygon(coordinates).buffer(0)
        if area.is_empty or area.bounds[2] - area.bounds[0] > 180:
            raise ValueError(f"Explicit antimeridian or empty-area handling needed for {parent}")
        acquisitions[parent] = (start, stop, area)
    return acquisitions, digests


def envelope(row):
    try:
        west, east, south, north = [float(row[key]) for key in ("minLongitude", "maxLongitude", "minLatitude", "maxLatitude")]
        lower, upper = utc(row["minTime"]), utc(row["maxTime"])
    except ValueError:
        return None
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        return None
    if not (-90 <= south <= north <= 90 and -180 <= west <= east <= 360 and lower <= upper):
        raise ValueError(f"Unexpected catalogue extent for {row['datasetID']}")
    if east <= 180:
        extent = box(west, south, east, north)
    elif west >= 180:
        extent = box(west - 360, south, east - 360, north)
    else:
        extent = box(west, south, 180, north).union(box(-180, south, east - 360, north))
    return lower, upper, extent


def catalogue_matches(rows, acquisitions):
    matches = []
    valid_rows = 0
    for row in rows:
        extent = envelope(row)
        if extent is None:
            continue
        valid_rows += 1
        lower, upper, region = extent
        for parent, (start, stop, area) in acquisitions.items():
            if lower <= stop and start <= upper:
                shared = area.intersection(region)
                if not shared.is_empty:
                    matches.append((parent, row["datasetID"], start, stop, shared, area))
    return valid_rows, sorted(matches, key=lambda item: (item[0], item[1]))


def noaa_catalogue(entry, acquisitions):
    provider, host = entry
    pattern = quote('".*(saildrone|sd[0-9]{4}).*"', safe="")
    body, catalog = read_public(f"{host}/tabledap/allDatasets.csv?{COORD_COLUMNS},title&datasetID=~{pattern}")
    if catalog["http_status"] != 200 or not body:
        raise RuntimeError(catalog)
    rows = csv_table(body)
    valid_rows, matches = catalogue_matches(rows, acquisitions)
    dataset, start, end = CONTROLS[provider]
    query = f"{host}/tabledap/{dataset}.csv?time,latitude,longitude&time%3E={start}&time%3C={end}"
    body, control = read_public(query)
    if control["http_status"] != 200 or not body:
        raise RuntimeError(control)
    control_rows = csv_table(body)
    valid = sum(
        utc(start) <= utc(row["time"]) <= utc(end)
        and math.isfinite(float(row["latitude"]))
        and math.isfinite(float(row["longitude"]))
        for row in control_rows
    )
    if valid == 0:
        raise RuntimeError("Valid public GPS position positive control missing")
    return provider, {
        "catalogue": catalog,
        "catalogue_rows": len(rows),
        "valid_time_and_geography_rows": valid_rows,
        "nominal_pairs": [{"parent": parent, "dataset": dataset} for parent, dataset, *_ in matches],
        "gps_query_control": control | {"valid_rows": valid, "all_rows": len(control_rows)},
    }


def hfr_pair(item):
    parent, dataset, start, stop, shared, area = item
    host = f"{HFR}/griddap/{dataset}"
    _dds_body, dds = read_public(f"{host}.dds")
    variables = re.findall(rb"\b\w+\s+(\w+)\[time\s*=", _dds_body)
    dds_variables = sorted({value.decode() for value in variables})

    west, south, east, north = shared.bounds
    if east - west > 5 or north - south > 5:
        # Large regional envelopes are only useful as a bounded five-degree check.
        center = shared.representative_point()
        west, east = max(west, center.x - 2.5), min(east, center.x + 2.5)
        south, north = max(south, center.y - 2.5), min(north, center.y + 2.5)
    stride = 5 if max(east - west, north - south) > 1 else 2
    floor = start.replace(minute=0, second=0, microsecond=0)
    ceil = floor + timedelta(hours=1)
    selectors = f"[({iso(floor)}):1:({iso(ceil)})][0][({south:.7f}):{stride}:({north:.7f})][({west:.7f}):{stride}:({east:.7f})]"
    query = f"{host}.csv?" + ",".join(variable + selectors for variable in CURRENT_FIELDS)
    body, record = read_public(query)
    rows = csv_table(body) if record["http_status"] == 200 and body else []
    event_time = start + (stop - start) / 2
    returned = {row["time"] for row in rows}
    finite = 0
    finite_near = 0
    finite_good_near = 0
    for row in rows:
        point = Point(float(row["longitude"]), float(row["latitude"]))
        if area.covers(point) and all(math.isfinite(float(row[key])) for key in CURRENT_FIELDS[:2]):
            finite += 1
            if abs(utc(row["time"]) - event_time) <= timedelta(hours=1):
                finite_near += 1
                finite_good_near += float(row["QCflag"]) == 1.0
    return {
        "parent": parent,
        "dataset": dataset,
        "nominal_intersection_deg2": round(shared.area, 7),
        "raw_start_utc": iso(start),
        "raw_stop_utc": iso(stop),
        "dds": dds | {"time_dependent_variables": dds_variables},
        "grid_read": record | {"spatial_stride": stride, "all_rows": len(rows)},
        "returned_times_near_start": sorted(value for value in returned if abs(utc(value) - event_time) <= timedelta(hours=1)),
        "number_of_distinct_returned_times": len(returned),
        "nearest_returned_time_residual_s": min((abs((utc(value) - event_time).total_seconds()) for value in returned), default=None),
        "in_parent_finite_vectors": finite,
        "in_parent_finite_vectors_within_1h": finite_near,
        "in_parent_finite_vectors_within_1h_qcflag_1": finite_good_near,
    }


def run(cache_path):
    acquisitions, digests = load_metadata(cache_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        noaa_future = pool.map(lambda entry: noaa_catalogue(entry, acquisitions), NOAA.items())
        body, catalog = read_public(f"{HFR}/tabledap/allDatasets.csv?{COORD_COLUMNS},griddap")
        if catalog["http_status"] != 200 or not body:
            raise RuntimeError(catalog)
        all_rows = csv_table(body)
        grid_rows = [row for row in all_rows if row["griddap"].strip()]
        valid_rows, matches = catalogue_matches(grid_rows, acquisitions)
        hfr_results = list(pool.map(hfr_pair, matches))
        noaa_results = dict(noaa_future)
    return {
        "ordinary_exact_parent_count": len(acquisitions),
        "ordinary_cache_metadata_sha256": digests,
        "decoded_response_cap_bytes_each": BODY_CAP,
        "noaa_public_USV_catalogues": noaa_results,
        "eurogoos_public_HFR": {
            "catalogue": catalog,
            "entries_catalogue": len(all_rows),
            "entries_griddap": len(grid_rows),
            "entries_griddap_valid_time_and_geography": valid_rows,
            "nominal_pairs_count": len(matches),
            "distinct_parents_with_pair": len({entry[0] for entry in matches}),
            "pairs_with_finite_current_vector_in_parent_and_1h": sum(
                result["in_parent_finite_vectors_within_1h"] > 0 for result in hfr_results
            ),
            "pairs_admitting_vessel_truth": 0,
            "pair_probes": hfr_results,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path, help="Ordinary 145-scene NASA CMR and CDSE metadata cache")
    parser.add_argument("receipt", type=Path, help="Aggregate JSON output file path")
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(args.catalogue_cache), indent=2) + "\n", encoding="utf-8")
