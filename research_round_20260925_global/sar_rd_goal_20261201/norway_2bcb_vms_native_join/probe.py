"""Aggregate official 2019 VMS fixes in public, matched Sentinel-1A reference windows."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import csv
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from zipfile import ZipFile

import requests
from shapely.geometry import Point, Polygon
from shapely.prepared import prep


INDEX = "https://www.fiskeridir.no/statistikk-tall-og-analyse/data-og-statistikk-om-yrkesfiske/apne-data-posisjonsrapportering-vms"
ARCHIVE = INDEX + "/_/attachment/download/46c58ae4-ef97-4341-8091-c0e6e2a91398:349529ab7b91aec15b07f395222854257186bdf8/posisjonsrapportering-vms-2019-pos.zip"
CMR = "https://cmr.earthdata.nasa.gov/search/"
MAX_ARCHIVE = 48 * 1024 * 1024
NODE = (14.38575, 68.9079)
BUFFER = timedelta(seconds=180)
DAY = "10.06.2019"


def great_circle_km(lon, lat):
    lon0, lat0 = map(radians, NODE)
    lon, lat = map(radians, (lon, lat))
    chord = sin((lat - lat0) / 2) ** 2 + cos(lat) * cos(lat0) * sin((lon - lon0) / 2) ** 2
    return 12742 * asin(sqrt(min(1, chord)))


def read(client, url, cap, params=None):
    with client.get(url, params=params, stream=True, timeout=(8, 35), allow_redirects=False,
                    headers={"Accept-Encoding": "identity"}) as response:
        data = response.raw.read(cap + 1, decode_content=True)
        if len(data) > cap or response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}, read {len(data)} B behind cap {cap}")
        return data, {"url": response.url, "status": response.status_code, "body_bytes": len(data),
                      "sha256": sha256(data).hexdigest(), "content_type": response.headers.get("Content-Type")}


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def geometry(client):
    raw_body, raw_receipt = read(client, CMR + "granules.json", 60_000, {"concept_id": "G1618034231-ASF"})
    raw_entry, = json.loads(raw_body)["feed"]["entry"]
    numbers = [float(t) for t in raw_entry["polygons"][0][0].split()]
    raw_poly = Polygon(zip(numbers[1::2], numbers[::2]))
    raw_window = [utc(raw_entry[key]) for key in ("time_start", "time_end")]
    burst_body, burst_receipt = read(client, CMR + "concepts/G3053869139-ASF.umm_json", 60_000)
    burst = json.loads(burst_body)
    points, = burst["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    burst_poly = Polygon([(point["Longitude"], point["Latitude"]) for point in points["Boundary"]["Points"]])
    burst_window = [utc(burst["TemporalExtent"]["RangeDateTime"][key]) for key in ("BeginningDateTime", "EndingDateTime")]
    if not all(poly.is_valid and poly.covers(Point(NODE)) for poly in (raw_poly, burst_poly)):
        raise ValueError("Metadata footprints failed station geometry checks")
    if "_031DC6_" not in burst["InputGranules"][0] or not raw_entry["producer_granule_id"].endswith("_2BCB"):
        raise ValueError("Metadata products are not from the same acquisition")
    return {"mother": (raw_poly, raw_window), "burst_12_vh": (burst_poly, burst_window)}, {
        "raw_name": raw_entry["producer_granule_id"], "raw_catalogue": raw_receipt, "burst_catalogue": burst_receipt,
        "burst_slc_parent": burst["InputGranules"][0],
    }


def gap(stamp, window):
    start, stop = window
    return max((start - stamp).total_seconds(), (stamp - stop).total_seconds(), 0.0)


def collect(archive, scopes):
    counts = defaultdict(int)
    scopes_ready = {name: (prep(poly), window) for name, (poly, window) in scopes.items()}
    results = {name: {key: set() for key in ("day", "extended", "exact")} for name in scopes}
    chosen = {name: {key: 0 for key in ("day", "extended", "exact")} for name in scopes}
    minimum_gap = {name: None for name in scopes}
    extended_diagnostics = {name: [] for name in scopes}
    near_station = {radius: {key: set() for key in ("day", "extended", "exact")} for radius in (5, 10, 20)}
    station_minimum_gap = dict.fromkeys(near_station)
    nearest_ext_station_km = None
    station_brackets = defaultdict(dict)
    seen_messages = set()
    with ZipFile(BytesIO(archive)) as z:
        entry, = z.infolist()
        if entry.filename != "VMS_2019.csv" or entry.file_size > 650_000_000:
            raise ValueError("Unexpected public ZIP member or uncompressed byte count")
        with z.open(entry) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source, delimiter=";")
            for row in reader:
                counts["annual_rows"] += 1
                time_field = row["Tidspunkt (UTC)"]
                if not time_field.startswith(DAY):
                    continue
                counts["target_day_rows"] += 1
                if row["Meldingstype (kode)"] != "POS":
                    continue
                try:
                    stamp = datetime.strptime(time_field, "%d.%m.%Y %H:%M:%S").replace(tzinfo=timezone.utc)
                    lon, lat = (float(row[field].replace(",", ".")) for field in ("Lengdegrad", "Breddegrad"))
                except ValueError:
                    continue
                if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                    continue
                message = row["Melding ID"]
                if message and message in seen_messages:
                    counts["duplicate_message_id_rows"] += 1
                    continue
                if message:
                    seen_messages.add(message)
                counts["valid_distinct_day_position_rows"] += 1
                call = row["Radiokallesignal"].strip()
                if not call:
                    counts["rows_without_deduplication_key"] += 1
                point = Point(lon, lat)
                distance = great_circle_km(lon, lat)
                for name, (mask, window) in scopes_ready.items():
                    if not mask.covers(point):
                        continue
                    delta = gap(stamp, window)
                    if minimum_gap[name] is None or delta < minimum_gap[name]:
                        minimum_gap[name] = delta
                    if delta <= BUFFER.total_seconds():
                        extended_diagnostics[name].append((delta, distance))
                    for key, limit in (("day", float("inf")), ("extended", BUFFER.total_seconds()), ("exact", 0)):
                        if delta <= limit:
                            chosen[name][key] += 1
                            if call:
                                results[name][key].add(call)
                burst_window = scopes["burst_12_vh"][1]
                delta = gap(stamp, burst_window)
                if delta <= BUFFER.total_seconds() and (nearest_ext_station_km is None or distance < nearest_ext_station_km):
                    nearest_ext_station_km = distance
                for radius, aggregates in near_station.items():
                    if distance > radius:
                        continue
                    if station_minimum_gap[radius] is None or delta < station_minimum_gap[radius]:
                        station_minimum_gap[radius] = delta
                    if call:
                        aggregates["day"].add(call)
                        if delta <= BUFFER.total_seconds():
                            aggregates["extended"].add(call)
                        if delta == 0:
                            aggregates["exact"].add(call)
                if distance <= 20 and call and delta <= 3600:
                    side = "before" if stamp < burst_window[0] else "after" if stamp > burst_window[1] else "inside"
                    previous = station_brackets[call].get(side)
                    if previous is None or delta < previous:
                        station_brackets[call][side] = delta
    return {
        "archive_uncompressed_csv_bytes": entry.file_size,
        "archive_member_name": entry.filename,
        "csv_aggregates": dict(counts),
        "matched_scopes": {name: {"utc": [t.isoformat() for t in window], "position_rows": chosen[name],
                                   "distinct_vessel_calls": {key: len(values) for key, values in results[name].items()},
                                   "minimum_time_gap_s_for_in_footprint_fix": minimum_gap[name],
                                   "extended_window_fixes_min_distance_km_from_node": round(min(dist for _, dist in extended_diagnostics[name]), 3) if extended_diagnostics[name] else None,
                                   "extended_window_fixes_max_time_gap_s": max((seconds for seconds, _ in extended_diagnostics[name]), default=None)}
                           for name, (_, window) in scopes.items()},
        "node_1_station_proximity_km": {radius: {"distinct_vessel_calls": {k: len(v) for k, v in aggregates.items()},
                                                "minimum_time_gap_s": station_minimum_gap[radius]}
                                       for radius, aggregates in near_station.items()},
        "closest_fix_km_from_node_within_burst_extended_window_globally": round(nearest_ext_station_km, 3) if nearest_ext_station_km is not None else None,
        "within_20km_of_node_1_and_bracket_within_hour_each_side_distinct_vessel_calls": sum("before" in v and "after" in v for v in station_brackets.values()),
    }


def audit():
    with requests.Session() as client:
        client.auth = lambda request: request
        scopes, receipts = geometry(client)
        archive, source = read(client, ARCHIVE, MAX_ARCHIVE)
        measured = collect(archive, scopes)
    return receipts | measured | {
        "vms_source": source, "published_scope": "civil commercial fishing-vessel telemetry",
        "node_window_extension_each_side_seconds": int(BUFFER.total_seconds()),
        "footprints_nominal": True, "interpolation_used": False, "individual_positions_or_keys_saved": False,
        "complete_scene_reference_admitted": False, "independent_full_scene_score": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    opt = parser.parse_args()
    opt.out.write_text(json.dumps(audit(), indent=2) + "\n", encoding="utf-8")
