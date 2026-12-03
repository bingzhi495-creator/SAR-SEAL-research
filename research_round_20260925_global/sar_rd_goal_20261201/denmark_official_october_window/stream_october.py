"""Stream a bounded official DMA prefix and aggregate a preregistered UTC window.

No raw, vessel, location or candidate output. Nominal Level-0 footprint only.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
from math import atan2, cos, degrees, hypot, radians, sin, sqrt
from pathlib import Path
import struct
import sys
import zlib

import requests
from shapely.geometry import Point
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "west_independent_reference_followup"))
from probe import ArchiveBytes, DMA, local_product_extent, read_inventory

HERE = Path(__file__).resolve().parent
DATE_TOKEN = b"26/10/2024 "
DAY = "2024-10-26"
PRODUCT = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7"
STEP = 1 << 20
BUDGET = 160 << 20
WINDOW_SECONDS = 180
CLASS_NAMES = {
    "cargo": "cargo", "tanker": "tanker", "passenger": "passenger",
    "fishing": "fishing", "tug": "tug", "towing": "tug",
    "sailing": "sailing", "pleasure": "pleasure",
}


def time_part(line):
    return line[len(DATE_TOKEN):len(DATE_TOKEN) + 8]


def typed_civilian(value):
    description = value.lower().strip()
    for label, result in CLASS_NAMES.items():
        if description == label or description.startswith(label + " "):
            return result
    return None


def utc_time(text):
    return datetime.strptime(text.strip(), "%d/%m/%Y %H:%M:%S").replace(tzinfo=timezone.utc)


def xyz(lon, lat):
    theta, phi = radians(lon), radians(lat)
    return cos(phi) * cos(theta), cos(phi) * sin(theta), sin(phi)


def midpoint(first, second, fraction):
    """Interpolate along the shorter great-circle arc."""
    a, b = xyz(*first), xyz(*second)
    cross = (a[1] * b[2] - a[2] * b[1],
             a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    angular = atan2(sqrt(sum(v * v for v in cross)), sum(x * y for x, y in zip(a, b)))
    if angular < 1.e-12:
        return first
    weights = sin((1 - fraction) * angular) / sin(angular), sin(fraction * angular) / sin(angular)
    x, y, z = (weights[0] * u + weights[1] * v for u, v in zip(a, b))
    return degrees(atan2(y, x)), degrees(atan2(z, hypot(x, y)))


def measure_pairs(tracks, gate, center, side_seconds):
    """Evaluate brackets, then geodesically interpolate unambiguous nearest fixes."""
    span = timedelta(seconds=side_seconds)
    paired, conflicting, midpoint_inside = 0, 0, 0
    for track in tracks:
        left = max((t for t in track if center - span <= t < center), default=None)
        right = min((t for t in track if center < t <= center + span), default=None)
        if left is None or right is None:
            continue
        paired += 1
        if len(track[left]) != 1 or len(track[right]) != 1:
            conflicting += 1
            continue
        proportion = (center - left) / (right - left)
        point = midpoint(next(iter(track[left])), next(iter(track[right])), proportion)
        midpoint_inside += int(gate.covers(Point(*point)))
    return paired, dict(unique_nearest_fixes=paired - conflicting, ambiguous_nearest_fixes=conflicting,
                        great_circle_midpoints_inside_nominal_polygon=midpoint_inside)


def consume(folder, outcome):
    _, meta = read_inventory(folder)
    products = local_product_extent(meta)
    parent = PRODUCT
    start, end, poly = products[parent]
    gate = prep(poly)
    bbox = poly.bounds
    center = start + (end - start) / 2
    lo = (start - timedelta(seconds=WINDOW_SECONDS)).strftime("%H:%M:%S").encode()
    hi = (end + timedelta(seconds=WINDOW_SECONDS)).strftime("%H:%M:%S").encode()
    target_url = f"{DMA}aisdk-{DAY}.zip"
    locate = ArchiveBytes(target_url, 1024)
    header = locate.range(0, 30)
    sig, _, _, codec = struct.unpack_from("<4sHHH", header)
    assert sig == b"PK\x03\x04" and codec == 8
    namesize, extrasize = struct.unpack_from("<HH", header, 26)
    offset = 30 + namesize + extrasize
    span_end = offset + BUDGET - locate.received
    partial = b""
    columns = None
    decoder = zlib.decompressobj(-15)
    timestamps_seen, backsteps = 0, 0
    maximum = b""
    counts, classes = Counter(), Counter()
    tracks = defaultdict(lambda: defaultdict(set))
    parsed_routes = set()
    reached = False
    requested_length = span_end - offset
    transferred = 0
    window_rows_all = 0
    range_header = f"bytes={offset}-{span_end-1}"
    with requests.get(target_url, headers={"Range":range_header,"Accept-Encoding":"identity"},
                      stream=True, timeout=(12,45)) as response:
        assert response.status_code == 206
        assert response.headers["Content-Range"] == f"bytes {offset}-{span_end-1}/{locate.length}"
        while transferred < requested_length:
            data = response.raw.read(min(STEP, requested_length - transferred))
            if not data:
                break
            transferred += len(data)
            expanded = partial + decoder.decompress(data)
            lines = expanded.split(b"\n")
            partial = lines.pop()
            if columns is None:
                c = next(csv.reader([lines.pop(0).decode("utf-8-sig")]))
                columns = {value.strip().lstrip("#").strip(): i for i, value in enumerate(c)}
            for line in lines:
                if not line.startswith(DATE_TOKEN):
                    continue
                token = time_part(line)
                timestamps_seen += 1
                if token < maximum:
                    backsteps += 1
                else:
                    maximum = token
                if token < lo or token > hi:
                    continue
                window_rows_all += 1
                row = next(csv.reader([line.decode("utf-8", errors="replace")]))
                if len(row) != len(columns):
                    continue
                at = utc_time(row[columns["Timestamp"]])
                transponder = row[columns["Type of mobile"]].strip().lower()
                label = typed_civilian(row[columns["Ship type"]])
                try:
                    lon = float(row[columns["Longitude"]])
                    lat = float(row[columns["Latitude"]])
                except ValueError:
                    continue
                if not bbox[0] <= lon <= bbox[2] or not bbox[1] <= lat <= bbox[3] or not gate.covers(Point(lon,lat)):
                    continue
                key = row[columns["MMSI"]].strip()
                kind = label if transponder in {"class a","class b"} and key.isdecimal() and len(key) == 9 else None
                counts["nominal_polygon_rows_in_parent_plus_minus_180s"] += 1
                if start <= at <= end:
                    counts["nominal_polygon_rows_in_exact_parent_interval"] += 1
                if kind is None:
                    counts["unverified_or_non_civilian_class_rows_in_nominal_polygon"] += 1
                    continue
                ident = key, at, lon, lat
                if ident in parsed_routes:
                    continue
                parsed_routes.add(ident)
                counts["deduplicated_explicit_civilian_rows_in_nominal_polygon"] += 1
                classes[kind] += 1
                tracks[key][at].add((lon, lat))
            # Continue two extra minutes past the reporting window before stopping.
            end_buffer = (end + timedelta(seconds=WINDOW_SECONDS + 120)).strftime("%H:%M:%S").encode()
            if maximum >= end_buffer:
                reached = True
                break
            if transferred % (16 << 20) == 0:
                print(f"Streamed {transferred // (1 << 20)} MiB, latest report clock {maximum.decode()}", flush=True)
    direct = sum(any(start <= t <= end for t in times) for times in tracks.values())
    bracketed, interpolation = {}, {}
    for lim in (30, 60, 120):
        bracketed[str(lim)], interpolation[str(lim)] = measure_pairs(tracks.values(), gate, center, lim)
    body = dict(source=target_url, official_object_bytes=locate.length,
                read_compressed_bytes=transferred + locate.received, compressed_ceiling_bytes=BUDGET,
                raw_product=parent, radar_level="Level-0", nominal_product_footprint_only=True,
                parent_start_utc=start.isoformat(), parent_end_utc=end.isoformat(),
                spread_before_start_and_after_end_seconds=WINDOW_SECONDS,
                parsed_day_timestamp_rows=timestamps_seen, out_of_order_relative_to_current_max=backsteps,
                decoded_latest_utc=f"{DAY}T{maximum.decode()}Z", decoded_through_entire_window=reached,
                nationwide_or_receiver_region_rows_in_window=window_rows_all,
                nominal_coverage_counts=dict(counts),
                classified_distinct_vessels_in_expanded_window=len(tracks),
                classified_distinct_vessels_with_direct_report_in_parent_interval=direct,
                classified_distinct_vessels_bracketed_around_mother_center=bracketed,
                classified_distinct_vessels_reporting_at_mother_center=sum(center in track for track in tracks.values()),
                interpolated_pair_diagnostics=interpolation,
                class_counts_over_unique_records=dict(classes),
                exports_only_aggregates=True, exact_searched_bursts_scored=False, radar_science_bytes_read=0)
    outcome.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    consume(Path(sys.argv[1]), HERE / "results.json")
