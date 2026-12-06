"""Join published civil camera metadata and the 145 previously verified RFInject parents."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import md5, sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import runpy
from zipfile import ZipFile

import numpy as np
from pyproj import CRS, Transformer
import requests
import shapely
from shapely.geometry import Point
from shapely.ops import transform

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT.parent / "sarfish_holdout_honduras_reference" / "probe.py"
WATER = "https://huggingface.co/datasets/oges/waterscenes/resolve/main/"
SEA = "https://huggingface.co/datasets/dronefreak/SeaDronesSee/resolve/main/"
SEA_ORIGINAL = "https://raw.githubusercontent.com/Ben93kie/SeaDronesSee/main/README.md"
SEATIZEN = "https://zenodo.org/api/records/15196438/files/session_doi.csv/content"
WINDOW = 180
GPS_BYTES = 18_480_439
INFO_BYTES = 2_308_461
COORDINATE = re.compile(r"^\s*(\d+)[^\d]+(\d+(?:\.\d+)?)\D*([NSEW])\s*$", re.I)


def fetch(url, limit, exact_bytes=None):
    wanted = {} if exact_bytes is None else {"Range": f"bytes=0-{exact_bytes - 1}"}
    with requests.get(url, headers=wanted, auth=lambda request: request,
                      timeout=(8, 20), stream=True) as response:
        response.raise_for_status()
        raw = response.raw.read(limit + 1, decode_content=True)
        span = response.headers.get("Content-Range")
        if exact_bytes is not None and (response.status_code != 206 or
                                       span != f"bytes 0-{exact_bytes - 1}/{exact_bytes}" or
                                       len(raw) != exact_bytes):
            raise ValueError("Expected complete, bounded range response")
        if len(raw) > limit:
            raise ValueError(f"Source exceeded its published bound: {url}")
        return raw, {"url": url, "http": response.status_code, "content_range": span,
                     "bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def time_utc(epoch):
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc)


def coordinate(text, maximum):
    match = COORDINATE.fullmatch(text)
    if match is None:
        raise ValueError("Not a geographic NMEA degrees-and-minutes coordinate")
    degrees, mins, direction = match.groups()
    deg = int(degrees) + float(mins) / 60
    if deg > maximum or float(mins) >= 60 or (maximum == 90) != (direction.upper() in {"N", "S"}):
        raise ValueError("Unusable geographic coordinate")
    return deg if direction.upper() in {"N", "E"} else -deg


def read_waterscenes():
    data, gps_response = fetch(WATER + "gps.zip", GPS_BYTES, GPS_BYTES)
    info, info_response = fetch(WATER + "information_list.csv", INFO_BYTES, INFO_BYTES)
    fields = list(csv.DictReader(StringIO(info.decode("utf-8-sig"))))
    frame_set = {int(row["id"]) for row in fields}
    source_position = Counter(row["Position"] for row in fields)
    frozen = []
    problems = Counter()
    with ZipFile(BytesIO(data)) as zip_file:
        members = [member for member in zip_file.infolist() if member.filename.endswith(".csv")]
        assert sum(member.file_size for member in members) < 20_000_000
        assert len(set(member.filename for member in members)) == len(members)
        for member in members:
            idx = int(Path(member.filename).stem)
            body = zip_file.read(member)
            rows = list(csv.DictReader(StringIO(body.decode("utf-8", errors="replace"))))
            if len(rows) != 1:
                problems["no_unique_sample"] += 1
                continue
            sample = rows[0]
            try:
                lat = coordinate(sample["latitude"], 90)
                lon = coordinate(sample["longitude"], 180)
                val = float(sample["timestamp"])
                if not 1.60e9 <= val < 1.70e9:
                    raise ValueError("Outside operational archive epoch")
            except (TypeError, ValueError):
                problems["invalid_coordinate_or_clock"] += 1
                continue
            if idx not in frame_set:
                problems["not_in_frame_metadata"] += 1
                continue
            frozen.append((idx, val, lon, lat))
    assert len(set(row[0] for row in frozen)) == len(frozen)
    date_rows = {time_utc(item[1]).date() for item in frozen}
    return np.asarray(frozen, dtype=float), {
        "sources": [gps_response, info_response], "frame_metadata_rows": len(fields),
        "frame_position_counts": dict(source_position), "gps_members": len(members),
        "georeferenced_frame_rows": len(frozen), "usable_epoch_utc_days": len(date_rows),
        "gps_members_missing_from_frame_information": problems.get("not_in_frame_metadata", 0),
        "frame_information_ids_without_gps_zip_member": len(frame_set - {int(Path(m.filename).stem) for m in members}),
        "excluded_record_reasons": dict(problems),
    }


def time_gap(begin, end, times):
    return np.maximum(np.maximum(begin - times, times - end), 0.0)


def compare_waterscenes(records, radar):
    epochs, lon, lat = records[:, 1], records[:, 2], records[:, 3]
    assert np.isfinite(epochs).all() and np.isfinite(lon).all() and np.isfinite(lat).all()
    assert lon.max() - lon.min() < 2 and lat.max() - lat.min() < 2
    longitude, latitude = float(np.median(lon)), float(np.median(lat))
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={latitude} +lon_0={longitude} +datum=WGS84 +units=m +no_defs"
    )
    distance_projection = Transformer.from_crs(4326, local_crs, always_xy=True)
    place = shapely.points(*distance_projection.transform(lon, lat))
    cloud = shapely.multipoints(np.column_stack((lon, lat))).convex_hull
    time_any = {shift: Counter() for shift in (0, -28800, 28800)}
    spatial_pairs = Counter()
    geo_gap_km = float("inf")
    near_any = {(shift, minutes): float("inf") for shift in time_any for minutes in (0, 1, 5)}
    time_scope = min(epochs), max(epochs)
    distinct_day_counts = Counter()
    sample_days = {time_utc(epoch).date() for epoch in epochs}
    for name, start, stop, radar_polygon in radar:
        hull_gap = float(radar_polygon.distance(cloud))
        inside = shapely.intersects_xy(radar_polygon, lon, lat) if hull_gap == 0 else np.zeros(len(lon), dtype=bool)
        spatial_pairs["camera_platform_inside_nominal_parent"] += int(inside.sum())
        spatial_pairs["parents_with_camera_platform_inside"] += int(inside.any())
        margins = {}
        if hull_gap < 5:
            projected = transform(distance_projection.transform, shapely.segmentize(radar_polygon, .02))
            distances = shapely.distance(projected, place)
            geo_gap_km = min(geo_gap_km, float(distances.min()) / 1_000)
            margins = {minutes: distances <= minutes * 1_000 for minutes in (0, 1, 5)}
            for kilometers, selected in margins.items():
                spatial_pairs[f"platform_pairs_within_{kilometers}_km"] += int(selected.sum())
        else:
            margins = {kilometers: np.zeros(len(lon), dtype=bool) for kilometers in (0, 1, 5)}
        distinct_day_counts["parent_dates_with_any_sample_day"] += int(start.date() in sample_days)
        for shift, counts in time_any.items():
            gaps = time_gap(start.timestamp(), stop.timestamp(), epochs + shift)
            in_window = gaps <= WINDOW
            counts["clock_pairs_within_180_s"] += int(in_window.sum())
            counts["parents_with_clock_pair_within_180_s"] += int(in_window.any())
            counts["clock_and_platform_inside_pairs"] += int((in_window & inside).sum())
            counts["smallest_clock_gap_seconds"] = min(counts.get("smallest_clock_gap_seconds", float("inf")),
                                                       float(gaps.min()))
            for kilometers, locations in margins.items():
                counts[f"clock_and_platform_within_{kilometers}_km_pairs"] += int((in_window & locations).sum())
                if locations.any():
                    key = (shift, kilometers)
                    near_any[key] = min(near_any[key], float(gaps[locations].min()))
    for shift, counts in time_any.items():
        for kilometers in (0, 1, 5):
            value = near_any[(shift, kilometers)]
            counts[f"minimum_clock_gap_among_platform_within_{kilometers}_km_s"] = (
                round(value, 3) if np.isfinite(value) else None
            )
        counts["smallest_clock_gap_seconds"] = round(counts["smallest_clock_gap_seconds"], 3)
    return {"pair_count": len(epochs) * len(radar), "radar_parents": len(radar),
            "utc_first_and_last_by_unix": [time_utc(t).isoformat() for t in time_scope],
            "geographic_count": dict(spatial_pairs), "date_count": dict(distinct_day_counts),
            "clock_and_location": time_any,
            "nearest_camera_platform_to_parent_reported_if_within_5_degrees_km": (round(geo_gap_km, 3)
                                                                                 if np.isfinite(geo_gap_km) else None)}


def check_seadrones(radar):
    official, off_proof = fetch(SEA_ORIGINAL, 20000)
    text = official.decode("utf-8")
    line, = [line for line in text.splitlines() if "gps_latitude" in line and "gps_longitude" in line]
    values = re.findall(r"'date_time': '([^']+)'", line)
    sample = [datetime.fromisoformat(value).replace(tzinfo=timezone.utc) for value in values]
    lat = float(re.search(r"'gps_latitude': ([0-9.]+)", line).group(1))
    lon = float(re.search(r"'gps_longitude': ([0-9.]+)", line).group(1))
    position = Point(lon, lat)
    gaps = [min(float(time_gap(first.timestamp(), last.timestamp(), instant.timestamp()))
                for _, first, last, _ in radar) for instant in sample]
    hull_count = sum(geo.covers(position) for *_, geo in radar)
    selected, proof = fetch(SEA + "data/images/val/shard_000/metadata.jsonl", 692414, 692414)
    rows = [json.loads(l) for l in selected.splitlines()]
    key_counts = Counter(key for row in rows for key in row)
    forbidden = {"gps", "time", "timestamp", "date_time", "gps_latitude", "gps_longitude", "utc", "longitude", "latitude"}
    card, card_proof = fetch(SEA + "README.md", 20000)
    assert b"GPS position and headings are left out" in card
    return {"official_readme_source": off_proof, "mirror_val_source": proof, "mirror_card_source": card_proof,
            "official_point_example_has_utc_offset_in_both_clocks": any(
                datetime.fromisoformat(value).tzinfo for value in values
            ), "official_example_clocks_differ_s": round(abs((sample[1]-sample[0]).total_seconds()), 3),
            "official_example_clock_sensitivity_min_temporal_gaps_s": gaps,
            "official_example_parents_containing_point": hull_count,
            "mirror_val_metadata_rows": len(rows), "mirror_val_field_counts": dict(key_counts),
            "mirror_val_rows_with_any_absolute_clock_or_gps_key": sum(bool(set(row) & forbidden) for row in rows),
            "scope": "one documentation example plus one entire published validation metadata shard; no full upstream join"}


def seatizen(radar):
    raw, proof = fetch(SEATIZEN, 100000)
    fields = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    air = [row for row in fields if "_UAV" in row["session_name"].upper()]
    country = Counter(row["session_name"].split("_")[1].split("-")[0] for row in air)
    days = Counter(row["date"] for row in air)
    qualified_days = {first.date().isoformat() for _, first, _, _ in radar}
    same_day = [row for row in air if row["date"] in qualified_days]
    with ThreadPoolExecutor(3) as pool:
        precise = list(pool.map(lambda row: seatizen_session(row, radar), same_day))
    return {"source": proof, "sessions": len(fields), "aerial_sessions": len(air),
            "aerial_country_counts": dict(country), "aerial_capture_days": len(days),
            "aerial_sessions_on_any_rfinject_utc_date": len(same_day),
            "parents_on_any_aerial_session_calendar_day": sum(first.date().isoformat() in days
                                                             for _, first, _, _ in radar),
            "aerial_annotation_scope": "coastal ecology; no verified explicit census of vessels",
            "index_contains_frame_clock_or_image_footprint": False,
            "same_day_zenodo_media_metadata": precise}


def seatizen_session(row, radar):
    doi_id = row["session_doi"].rsplit(".", 1)[-1]
    redirected = f"https://zenodo.org/api/records/{doi_id}"
    detail_raw, query_proof = fetch(redirected, 70_000)
    detail = json.loads(detail_raw)
    meta_file, = [item for item in detail["files"] if item["key"] == "METADATA.zip"]
    metadata_cap = int(meta_file["size"])
    actual_url = f"https://zenodo.org/api/records/{detail['id']}/files/METADATA.zip/content"
    assert actual_url == meta_file["links"]["self"] and metadata_cap <= 15_000_000
    archive, archive_proof = fetch(actual_url, metadata_cap, metadata_cap)
    assert meta_file["checksum"] == "md5:" + md5(archive).hexdigest()
    with ZipFile(BytesIO(archive)) as zip_file:
        member, = [item for item in zip_file.infolist() if item.filename.rsplit("/", 1)[-1] == "metadata.csv"]
        assert member.file_size <= 40_000_000
        sheet = zip_file.read(member).decode("utf-8-sig")
    frames = list(csv.DictReader(StringIO(sheet)))
    loc = [(float(frame["GPSLongitude"]), float(frame["GPSLatitude"])) for frame in frames
           if frame.get("GPSLongitude") and frame.get("GPSLatitude")]
    all_points = shapely.points(np.asarray(loc))
    session_hull = shapely.multipoints(np.asarray(loc)).convex_hull
    controls = [poly for _, start, _, poly in radar if start.date().isoformat() == row["date"]]
    # The approximate 5° threshold is an ample exclusion band only, not a physical FOV.
    span = {"same_date_parents": len(controls),
            "points_inside_or_within_5_degrees_pairs": sum(
                int((shapely.distance(poly, all_points) <= 5).sum()) for poly in controls),
            "hull_minimum_angular_separation_degrees": round(min(poly.distance(session_hull) for poly in controls), 3)}
    clock = [frame.get("DateTimeOriginal", "") for frame in frames]
    return {"published_record": detail["id"], "session_calendar_date": row["date"],
            "catalogue": query_proof, "metadata_archive": archive_proof, "frame_metadata_rows": len(frames),
            "gps_coordinate_rows": len(loc), "camera_original_timestamp_rows": sum(map(bool, clock)),
            "camera_timestamp_rows_with_explicit_offset": sum(
                bool(re.search(r"(?:[+-]\d\d:\d\d|Z)$", time)) for time in clock),
            "explicit_utc_link_columns_present": sorted(set(frames[0]) & {"GPSDatetime", "GPSTimeStamp", "GPSDateStamp", "OffsetTimeOriginal"}),
            "space_screen": span}


def run(catalog_cache):
    namespace = runpy.run_path(str(REGISTRY))
    registry = namespace["registry"](catalog_cache)
    radar = []
    for name, geom in registry.items():
        _, first, last = namespace["parse"](name)
        radar.append((name, namespace["utc"](first), namespace["utc"](last), geom))
    with ThreadPoolExecutor(3) as pool:
        main = pool.submit(read_waterscenes)
        sea = pool.submit(check_seadrones, radar)
        atlas = pool.submit(seatizen, radar)
        records, water = main.result()
        water.update(compare_waterscenes(records, radar))
        return {"parent_count": len(radar), "window_seconds": WINDOW, "WaterScenes": water,
                "SeaDronesSee": sea.result(), "Seatizen": atlas.result(),
                "newly_scoreable_vessel_references": 0, "newly_scoreable_area_km2": 0,
                "imagery_raw_radar_or_annotation_positions_persisted": False, "satellite_waveform_bytes_read": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_rfinject_metadata_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.ordinary_rfinject_metadata_cache)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
