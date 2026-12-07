"""Read bounded civil survey and incident sources for public Sentinel-1A RAW 2BCB."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import cos, radians
from pathlib import Path

import requests
from shapely.geometry import Point, Polygon
from shapely.ops import transform


CMR = "https://cmr.earthdata.nasa.gov/search/"
ICES = "https://eggsandlarvae.ices.dk/api/getEggsAndLarvaeDataEH"
NORVTS = "https://kystdatahuset.kystverket.no/ws/api/kystinfo/norvts-incidents-public"
TARGET = "2019-06-10"
INCIDENT_WINDOWS = ("2019-06-10", "2019-06", "2024-06-10", "2024-06")
WINDOW_BUFFER = timedelta(seconds=180)
CAP = 1_500_000


def read(url, *, params=None, query=None):
    with requests.Session() as client:
        client.auth = lambda request: request
        with client.request("POST" if query else "GET", url, params=params, json=query, timeout=(7, 20),
                            headers={"Accept": "application/json", "Accept-Encoding": "identity"},
                            stream=True, allow_redirects=False) as response:
            body = response.raw.read(CAP + 1, decode_content=True)
            if response.status_code != 200 or len(body) > CAP:
                raise RuntimeError(f"Unexpected public source HTTP {response.status_code}, body {len(body)} B")
            return json.loads(body), {"url": response.url, "method": "POST" if query else "GET", "status": response.status_code,
                                      "bytes": len(body), "sha256": sha256(body).hexdigest()}


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def scopes():
    raw, raw_r = read(CMR + "granules.json", params={"concept_id": "G1618034231-ASF"})
    row, = raw["feed"]["entry"]
    coords = list(map(float, row["polygons"][0][0].split()))
    shape = Polygon(zip(coords[1::2], coords[::2]))
    period = tuple(utc(row[k]) for k in ("time_start", "time_end"))
    burst, burst_r = read(CMR + "concepts/G3053868896-ASF.umm_json")
    boundary, = burst["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    grouped = Polygon([(p["Longitude"], p["Latitude"]) for p in boundary["Boundary"]["Points"]])
    clock = burst["TemporalExtent"]["RangeDateTime"]
    burst_period = tuple(utc(clock[x]) for x in ("BeginningDateTime", "EndingDateTime"))
    if not row["producer_granule_id"].endswith("2BCB") or "_031DC6_" not in burst["InputGranules"][0]:
        raise ValueError("The public catalogues do not describe the same acquisition")
    return {"raw": (shape, period), "group_21_vh": (grouped, burst_period)}, {
        "raw_name": row["producer_granule_id"], "raw_catalogue": raw_r, "group_21_vh_catalogue": burst_r,
        "raw_clock_utc": [t.isoformat() for t in period], "group_21_vh_clock_utc": [t.isoformat() for t in burst_period],
    }


def approximate_distance_to_nominal_footprint(point, polygon):
    scale = 111.195
    lon_scale = scale * cos(radians(point.y))
    centered = transform(lambda x, y: ((x - point.x) * lon_scale, (y - point.y) * scale), polygon)
    return centered.distance(Point(0, 0))


def unpack_haul(row):
    timestamp = datetime(*(int(row[key]) for key in ("year", "month", "day", "hour", "minute")), tzinfo=timezone.utc)
    point = Point(float(row["startLongitude"]), float(row["startLatitude"]))
    if not (-180 <= point.x <= 180 and -90 <= point.y <= 90):
        raise ValueError("Invalid haul location")
    return timestamp, point


def nearest_time_only(records, window):
    start, stop = window
    return min(records, key=lambda record: max((start - record[0]).total_seconds(), (record[0] - stop).total_seconds(), 0))


def measure_hauls(raw_rows, geometry):
    records = [unpack_haul(row) for row in raw_rows]
    day = [row for row in records if row[0].date().isoformat() == TARGET]
    summary = {"month_records": len(records), "target_day_records": len(day)}
    for name, (polygon, window) in geometry.items():
        start, stop = window
        measured = [row for row in records if polygon.covers(row[1])]
        day_measured = [row for row in measured if row[0].date().isoformat() == TARGET]
        nearby = [row for row in day if start - WINDOW_BUFFER <= row[0] <= stop + WINDOW_BUFFER]
        closest, position = nearest_time_only(day, window)
        summary[name] = {
            "inside_footprint_any_survey_day": len(measured), "inside_footprint_target_day": len(day_measured),
            "near_time_anywhere": len(nearby), "near_time_and_footprint": sum(polygon.covers(row[1]) for row in nearby),
            "inside_footprint_at_nominal_minute_start_in_exact_raw_clock": sum(start <= t <= stop for t, _ in day_measured),
            "closest_target_day_minutes_time_gap_s": max((start - closest).total_seconds(), (closest - stop).total_seconds(), 0),
            "approx_distance_km_of_closest_in_time_to_footprint": round(approximate_distance_to_nominal_footprint(position, polygon), 3),
        }
    return summary


def incidents(key, geometry):
    start = key if len(key) == 10 else key + "-01"
    end = key if len(key) == 10 else key + "-30"
    query = {"startTime": start + "T00:00:00Z", "endTime": end + "T23:59:59Z"}
    response, receipt = read(NORVTS, query=query)
    if response["success"] is not True or not isinstance(response["data"], list):
        raise ValueError("NorVTS did not return a successful event list")
    locations = []
    date_precision = Counter()
    for row in response["data"]:
        if row["lng"] is not None and row["lat"] is not None:
            coords = float(row["lng"]), float(row["lat"])
            if -180 <= coords[0] <= 180 and -90 <= coords[1] <= 90:
                locations.append(Point(coords))
        clock = row.get("dato")
        try:
            dt = datetime.fromisoformat(clock.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            date_precision["missing_or_unrecognized"] += 1
        else:
            clock_key = "midnight_or_date_only" if not (dt.hour or dt.minute or dt.second or dt.microsecond) else "non_midnight"
            date_precision[clock_key] += 1
    return {
        "request_window_utc": query, "anonymous_receipt": receipt, "service_success": True,
        "national_public_events": len(response["data"]), "events_with_valid_position_fields": len(locations),
        "date_string_diagnostics": dict(date_precision),
        "inside_nominal_2bcb_footprints": {name: sum(poly.covers(point) for point in locations) for name, (poly, _) in geometry.items()},
    }


def audit():
    geometry, receipt = scopes()
    study, ices = read(ICES, params={"YearBegining": 2019, "YearEnd": 2019, "Month": 6})
    actual, discarded = [], 0
    for row in study:
        try:
            unpack_haul(row)
        except (ValueError, TypeError):
            discarded += 1
        else:
            actual.append(row)
    with ThreadPoolExecutor(max_workers=4) as executor:
        ops = list(executor.map(lambda key: incidents(key, geometry), INCIDENT_WINDOWS))
    return receipt | {
        "ices_haul_metadata": ices, "ices_haul_records_returned": len(study), "ices_invalid_time_or_position": discarded,
        "ices_distinct_in_survey_platform_codes": len(set(row["ship"] for row in actual)),
        "ices_all_platforms": measure_hauls(actual, geometry),
        "ices_brennholm_field_code_58BQ": measure_hauls([row for row in actual if row["ship"] == "58BQ"], geometry),
        "ices_haul_start_precision": "UTC whole minute in EH definition",
        "norvts_operational_event_queries": dict(zip(INCIDENT_WINDOWS, ops)),
        "coordinates_or_individual_record_identifiers_saved": False,
        "precise_echo_aligned_vessel_reference_count": 0, "complete_scene_census_admitted": False,
        "formal_scored_area_km2": 0.0, "independent_full_scene_score": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(audit(), indent=2) + "\n", encoding="utf-8")
