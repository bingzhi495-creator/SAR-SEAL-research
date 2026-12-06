"""Cross-check the Baltimore dual-look fixed clock with the complete published NOAA AIS day."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from base64 import b64encode
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import sys
from time import sleep

import requests

from pyproj import Geod
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
LOCK = PUB / "baltimore_two_look_static"
sys.path[:0] = [str(PUB / "long_beach_first_blind"), str(PUB / "independent_open_pair_novel")]
import stream_ais
from boston_pair import get
from water_grid import reconstruct

DAY = "2024-03-28"
DAY_BYTES = 215_015_096
DAY_ETAG = "0x8DE89A8849A12C8"
DAY_MD5 = "LK3pCE8gyQUatdyfFsiKmw=="
ALLOWED_TYPES = frozenset(range(60, 90)) | {30,31,32,33,34,36,37,50,52,53,54,58}
GEOD = Geod(ellps="WGS84")


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def point(row):
    return Point(row[1:3])


def summarize(rows, start, midpoint, stop, spatial, associations=None):
    tracks = defaultdict(set)
    for key, seconds, longitude, latitude, vessel_type in rows:
        tracks[key].add((seconds, longitude, latitude, vessel_type))
    result = {role: Counter(all_typed_civilian=0, cargo_tanker=0, other_civilian=0)
              for role in ("direct_full_acquisition_overlap", "near30", "bracket60", "bracket120", "tight_union")}
    excluded = Counter()
    for key, records in tracks.items():
        if not (key.isdigit() and len(key) == 9 and 201 <= int(key[:3]) <= 775):
            excluded["nonstandard_station_key"] += 1
            continue
        types = {row[3] for row in records}
        if types - ALLOWED_TYPES or len({item // 10 for item in types}) != 1:
            excluded["missing_excluded_or_inconsistent_type"] += 1
            continue
        ordered = sorted(records)
        times = {row[0] for row in ordered}
        if len(times) != len(ordered):
            excluded["discordant_same_second"] += 1
            continue
        cohort = "cargo_tanker" if min(types) >= 70 else "other_civilian"
        def nearest(gate):
            options = [row for row in ordered if gate(row[0]) and spatial.covers(point(row))]
            return [point(min(options, key=lambda row: abs(row[0] - midpoint)))] if options else []

        roles = {"direct_full_acquisition_overlap": nearest(lambda t: start <= t <= stop),
                 "near30": nearest(lambda t: abs(t - midpoint) <= 30),
                 "bracket60": [], "bracket120": []}
        left = next((row for row in reversed(ordered) if row[0] <= midpoint), None)
        right = next((row for row in ordered if row[0] > midpoint), None)
        if left and right:
            max_time = max(midpoint - left[0], right[0] - midpoint)
            if max_time <= 120:
                duration = right[0] - left[0]
                bearing, _, meters = GEOD.inv(left[1], left[2], right[1], right[2])
                if meters / duration <= 50 * 1852 / 3600:
                    x, y, _ = GEOD.fwd(left[1], left[2], bearing, meters * (midpoint - left[0]) / duration)
                    interpolated = Point(x, y)
                    roles["bracket120"] = [interpolated] if spatial.covers(interpolated) else []
                    roles["bracket60"] = roles["bracket120"] if max_time <= 60 else []
        roles["tight_union"] = roles["direct_full_acquisition_overlap"] + roles["near30"] + roles["bracket60"]
        for role, accepted in roles.items():
            if accepted:
                result[role]["all_typed_civilian"] += 1
                result[role][cohort] += 1
                if associations is not None:
                    associations[role][key] = accepted
    return {"references": result, "excluded_stations": excluded, "distinct_station_keys_in_input": len(tracks)}


def scene_outline(entry):
    body = get(entry["STAC"], 140_000)
    doc = json.loads(body)
    return shape(doc["geometry"]), {"url": entry["STAC"], "bytes": len(body), "sha256": sha256(body).hexdigest()}


def read_chunk(start, etag):
    stop = min(start + stream_ais.BLOCK, DAY_BYTES) - 1
    headers = {"Range": f"bytes={start}-{stop}", "If-Match": etag,
               "Accept-Encoding": "identity", "x-ms-range-get-content-md5": "true"}
    for attempt in range(3):
        try:
            with requests.get(stream_ais.URL, headers=headers, auth=lambda request: request, stream=True,
                              allow_redirects=False, timeout=(10, 22)) as reply:
                reply.raise_for_status()
                assert reply.status_code == 206 and reply.headers["ETag"] == etag
                assert reply.headers["Content-Range"] == f"bytes {start}-{stop}/{DAY_BYTES}"
                expected = stop - start + 1
                data = bytearray()
                for block in reply.iter_content(64_000):
                    data.extend(block)
                    assert len(data) <= expected
                assert len(data) == expected
                if "Content-MD5" in reply.headers:
                    assert b64encode(md5(data).digest()).decode() == reply.headers["Content-MD5"]
                return data
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(attempt+1)


def main(replay=False):
    radar_path = LOCK / "radar_lock.json"
    radar = json.loads(radar_path.read_bytes())
    source_path = LOCK / "source.json"
    specification = json.loads(source_path.read_bytes())
    assert sha256(source_path.read_bytes()).hexdigest() == radar["source_spec_sha256"]
    with ThreadPoolExecutor(2) as pool:
        scenes = list(pool.map(scene_outline, specification["sensors"]))
    common = scenes[0][0].intersection(scenes[1][0])
    starts, middles, ends = zip(*(source["first_central_last_utc"] for source in radar["sensors"]), strict=True)
    start, stop = max(map(utc, starts)), min(map(utc, ends))
    midpoint = sum(map(utc, middles)) / len(middles)
    assert start < midpoint < stop and not common.is_empty
    source_url = f"https://noaaocm.blob.core.windows.net/ais/csv2/csv2024/ais-{DAY}.csv.zst"
    stream_ais.URL, stream_ais.DAY, stream_ais.SIZE = source_url, DAY, DAY_BYTES
    stream_ais.chunk = read_chunk
    with ThreadPoolExecutor(3) as pool:
        grid_job = pool.submit(reconstruct, specification, radar, common)
        ais_job = pool.submit(stream_ais.read, midpoint, common.bounds)
        if replay:
            from locked_ranks import replay as locked_replay, score
            rank_job = pool.submit(locked_replay, specification, radar, common)
        try:
            water, grid = grid_job.result()
            print(f"Reconstructed common wet grid: {grid}", flush=True)
        except (ValueError, OSError) as err:
            water, grid = None, dict(exact_grid_recovered=False, error_type=type(err).__name__)
            print("Common water reconstruction unavailable. Retaining the STAC outline upper bound.", flush=True)
        rows, source = ais_job.result()
        candidates, rank_receipt = None, None
        if replay:
            try:
                candidates, rank_receipt = rank_job.result()
            except (AssertionError, ValueError, OSError, requests.RequestException) as exc:
                rank_receipt = {"status": "unavailable", "error_type": type(exc).__name__, "reason": str(exc)[:180]}
    assert source["etag"].strip('"') == DAY_ETAG and source["verified_whole_md5"] == DAY_MD5
    upper = summarize(rows, start, midpoint, stop, common)
    known_incident = os.environ.get("BALTIMORE_PUBLIC_INCIDENT_STATION")
    identity_check = None
    associations = defaultdict(dict)
    if known_incident:
        assert len(known_incident) == 9 and known_incident.isdigit()
        incident = [row for row in rows if row[0] == known_incident]
        identity_check = {
            "official_identity_checked_in_memory": True,
            "incident_station_reports_in_padded_time_space_scope": len(incident),
            "other_station_common_stac_counts": summarize(
                [row for row in rows if row[0] != known_incident], start, midpoint, stop, common),
            "other_station_common_water_counts": summarize(
                [row for row in rows if row[0] != known_incident], start, midpoint, stop, water, associations) if water is not None else None,
        }
    if not known_incident and candidates is not None and water is not None:
        summarize(rows, start, midpoint, stop, water, associations)
    report = {
        "utc_centers": middles,
        "utc_full_overlap": [max(starts), min(ends)],
        "radar_lock_sha256": sha256(radar_path.read_bytes()).hexdigest(),
        "radar_common_water_cells": radar["jointly_comparable_cells"],
        "radar_common_water_km2": radar["sampled_area_estimate_km2"],
        "common_stac_outlines": [scene[1] for scene in scenes],
        "full_official_day": source,
        "common_stac_reference_bound": upper,
        "water_grid": grid,
        "common_water_grid_reference": summarize(rows, start, midpoint, stop, water) if water is not None else None,
        "optional_incident_station_check": identity_check,
        "own_fixed_rank_replay": rank_receipt,
        "known_positive_alignment": score(candidates, associations, specification["crs"])
        if candidates is not None and associations and grid["exact_grid_recovered"] else None,
        "new_radar_signal_bytes": 0 if not replay else None,
        "bulk_or_individual_AIS_records_saved": 0,
        "formal_detector_metrics": None,
    }
    body = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output = "rank_replay.json" if replay else "result.json"
    (HERE / output).write_text(body, encoding="utf-8", newline="\n")
    print(body)


if __name__ == "__main__":
    main("--replay" in sys.argv[1:])
