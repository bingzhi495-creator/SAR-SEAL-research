"""Check observed public shore-camera frames against known civil radar acquisition clocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from PIL import Image
import requests
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import transform

OFOT = "https://www.ofotfjorden.no/"
ERDC = "https://coastalimaging.erdc.dren.mil/"
KYST = "https://mobvaer.kystverket.no/v4/"
AUGUST = "charleston_capella_august_admission/admission.json"
SEPTEMBER = "charleston_webcoos_reference/receipt.json"
CLOCK = re.compile(r"\d{8}T\d{6}Z")


def receipt(body, response):
    return {
        "status": response.status_code,
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "content_type": response.headers.get("Content-Type"),
        "content_range": response.headers.get("Content-Range"),
    }


def read(url, maximum, *, params=None, prefix=None):
    headers = {"Range": f"bytes=0-{prefix - 1}"} if prefix else {}
    with requests.get(
        url, params=params, headers=headers, stream=True, auth=lambda req: req, timeout=12
    ) as response:
        body = response.raw.read(maximum + 1, decode_content=True)
        if len(body) > maximum:
            raise ValueError(f"Response exceeded bound at {url}")
        return body, receipt(body, response)


def parse_utc(value):
    value = re.sub(r"(\.\d{6})\d+Z$", r"\1Z", value)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def list_snaps(station_date):
    station, day = station_date
    prefix = f"Raw/Obliques/c1/{day.replace('-', '_')}/"
    body, status = read(
        f"{ERDC}{station}/", 64_000,
        params={"list-type": 2, "prefix": prefix, "max-keys": 100},
    )
    root = ET.fromstring(body)
    if status["status"] != 200 or root.findtext("{*}IsTruncated") != "false":
        raise ValueError(f"Camera index not confirmed authoritative and complete for {station_date}")
    frames = []
    for item in root.findall("{*}Contents"):
        key = item.findtext("{*}Key")
        if key.endswith(".snap.jpg"):
            value = CLOCK.search(key).group()
            utc = datetime.strptime(value, "%Y%m%dT%H%M%SZ").isoformat() + "Z"
            frames.append((utc, key, int(item.findtext("{*}Size"))))
    return station_date, (sorted(frames), {"station": station, "prefix": prefix, "snapshot_count": len(frames), **status})


def nearest_frame(frames, start, end):
    candidates = []
    for clock, key, size in frames:
        time = parse_utc(clock)
        gap = max((start - time).total_seconds(), (time - end).total_seconds(), 0)
        candidates.append((gap, clock, key, size))
    return min(candidates)


def inspect_jpeg(station, frame, maximum=65_536):
    _, _, key, size = frame
    amount = min(maximum, size)
    with requests.get(
        f"{ERDC}{station}/{key}", headers={"Range": f"bytes=0-{amount - 1}"},
        stream=True, auth=lambda req: req, timeout=16,
    ) as response:
        body = response.raw.read(amount, decode_content=True)
        response_status = receipt(body, response)
    if response_status["status"] not in (200, 206) or not body.startswith(b"\xff\xd8"):
        raise ValueError("Expected actual archived JPEG data")
    image = Image.open(io.BytesIO(body))
    return {
        "station": station,
        "path": key,
        "catalogue_object_bytes": size,
        "decoded_dimensions_from_jpeg_header": list(image.size),
        "contains_exif_time_field_in_header": any(key in image.getexif() for key in (306, 36867, 36868)),
        **response_status,
    }


def nominal_pier_distance(urls):
    # USACE pier permit and an independently measured NOAA station give a public position bracket.
    pier_positions = [(-79.9397, 32.6550), (-79.938, 32.652)]
    sources = []
    footprints = []
    for url in urls:
        body, status = read(url, 65_000)
        result = json.loads(body)
        # September output contains metadata URLs and already decoded STAC receipts.
        geom = result.get("geometry")
        sources.append({"url": url, "stac_geometry_present": bool(geom), **status})
        if geom:
            footprints.append(shape(geom))
    if len(footprints) != 2:
        return {"pier_position_proxy_distance_km": None, "sources": sources}
    common = footprints[0].intersection(footprints[1])
    meters_lat = 111_132.0
    meters_lon = 111_320.0 * math.cos(math.radians(32.655))
    metric = transform(lambda lon, lat: (lon * meters_lon, lat * meters_lat), common)
    distances = [
        metric.distance(Point(lon * meters_lon, lat * meters_lat)) / 1000
        for lon, lat in pier_positions
    ]
    return {"pier_position_proxy_distance_km": [round(v, 6) for v in distances], "sources": sources}


def radar_cases(ordinary):
    august = json.loads((ordinary / AUGUST).read_bytes())["case_results"]
    result = [
        ("follybeach02", row["full_utc"][0], row["full_utc"][2], [row["stac"], row["gec_stac"]])
        for row in august
    ]
    september = json.loads((ordinary / SEPTEMBER).read_bytes())
    lo, hi = september["reference_pulse_window_utc"]
    return result + [
        ("follybeach02", lo, hi, [item["url"] for item in september["public_nominal_geometry_sources"].values()]),
        ("bostonharbor", "2025-03-15T02:19:47.002169Z", "2025-03-15T02:19:55.984344Z", []),
        ("fireisland", "2024-10-01T00:11:35.225968Z", "2024-10-01T00:11:51.136320Z", []),
    ]


def no_overlap_check(project_public, catalogue):
    cases = radar_cases(project_public)
    requests_to_make = {
        (station, begin[:10]) for station, begin, _, _ in cases
    } | {("bostonharbor", "2025-03-14"), ("manasquan", "2024-10-01")}
    with ThreadPoolExecutor(max_workers=8) as pool:
        camera_lists = dict(pool.map(list_snaps, sorted(requests_to_make)))
    acquisition_results = []
    for station, begin, end, geometries in sorted(cases, key=lambda case: case[1]):
        frames, _ = camera_lists[station, begin[:10]]
        if station == "bostonharbor":
            # Include the adjacent UTC date for the early-morning centre.
            frames = frames + camera_lists["bostonharbor", "2025-03-14"][0]
        start, stop = parse_utc(begin), parse_utc(end)
        frame = nearest_frame(frames, start, stop) if frames else None
        acquisition_results.append({
            "station": station,
            "pulse_start_utc": begin,
            "pulse_end_utc": end,
            "archive_frames_tested": len(frames),
            "inside_pulse_interval": sum(start <= parse_utc(t) <= stop for t, _, _ in frames),
            "nearest_archive_clock": frame[1] if frame else None,
            "nearest_seconds_to_pulses": frame[0] if frame else None,
            "nominal_footprint_check": nominal_pier_distance(geometries) if geometries else None,
        })
    closest = min(
        (case for case in acquisition_results if case["nearest_seconds_to_pulses"] is not None),
        key=lambda case: case["nearest_seconds_to_pulses"],
    )
    station, day = closest["station"], closest["pulse_start_utc"][:10]
    frame = nearest_frame(
        camera_lists[station, day][0],
        parse_utc(closest["pulse_start_utc"]), parse_utc(closest["pulse_end_utc"]),
    )
    archive_body, archive_page = read(f"{OFOT}arkiv", 140_000)
    archive_page["published_time_range_text"] = re.search(
        r"Arkivet har[^<]+", archive_body.decode()
    ).group()
    exact_date_checks = {}
    for day in ("2019-06-10", "2022-01-01"):
        body, status = read(
            f"{OFOT}api/archive/canon/thumb", 16_000, params={"date": day}, prefix=256
        )
        exact_date_checks[day] = {"jpeg_prefix": body.startswith(b"\xff\xd8"), **status}
    raw = json.loads((catalogue / "cmr0.json").read_bytes())
    product = next(value for key, value in raw.items() if key.endswith("_2BCB"))
    fjord_search = box(15.6, 68.0, 18.25, 68.7)
    try:
        _, kyst_stations = read(f"{KYST}stations", 100_000)
    except requests.RequestException as exc:
        kyst_stations = {"transport_exception": type(exc).__name__}
    return {
        "norway": {
            "timelapse_archive": f"{OFOT}arkiv",
            "documented_kystverket_station_endpoint": f"{KYST}stations",
            "kystverket_station_request": kyst_stations,
            "archive_page": archive_page,
            "date_checks": exact_date_checks,
            "product": product["product"],
            "ofotfjord_regional_bbox_intersects_parent_raw": (
                Polygon(product["points"][0]).intersection(fjord_search).area > 0
            ),
        },
        "us_public_commercial_cphd": {
            "provider": ERDC,
            "camera_day_indexes": [status for _, status in camera_lists.values()],
            "radar_clock_comparisons": acquisition_results,
            "closest_archived_jpeg_header": inspect_jpeg(station, frame),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--catalogue", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = no_overlap_check(args.public, args.catalogue)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
