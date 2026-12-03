"""Verify one official NOAA day and admit fixed Charleston scenes without writing AIS rows."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
import struct
import sys
import time
import zlib

import numpy as np
import pandas as pd
from pyproj import Geod
import requests
import shapely
from shapely.geometry import Point, shape
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "charleston_capella_august_admission"
sys.path.insert(0, str(OLD))
import admit

DAY = "2024-08-11"
GEOD = Geod(ellps="WGS84")
TYPES = ("direct_interval", "nearest_30s", "bracket_60s", "bracket_120s")
BUFFER = 256 * 1024
OUTPUT_BUFFER = 1024 * 1024
DEADLINE_SECONDS = 420
LOCAL_ROW_CAP = 20_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_range(session, source, start, stop):
    expected = f"bytes {start}-{stop}/{source['object_bytes']}"
    response = session.get(source["url"], headers={
        "Accept-Encoding": "identity", "Range": f"bytes={start}-{stop}",
        "If-Match": source["etag"]}, stream=True, timeout=(9, 15), allow_redirects=False)
    if (response.status_code != 206 or response.headers.get("Content-Range") != expected
            or response.headers.get("ETag") != source["etag"]
            or response.headers.get("Content-Encoding", "identity") != "identity"
            or int(response.headers.get("Content-Length", 0)) != stop - start + 1):
        response.close()
        raise ValueError(f"Unverified range response {response.status_code}")
    return response


def blocks(source, state):
    with requests.Session() as session:
        session.trust_env = False
        with exact_range(session, source, 0, 63) as response:
            header = response.content
        state["local_header_bytes"] = len(header)
        require(len(header) == 64 and header.startswith(b"PK\x03\x04"), "Unexpected ZIP header")
        flags, compression = struct.unpack_from("<HH", header, 6)
        require(compression == 8 and not flags & 1, "Require an unencrypted Deflate member")
        name_bytes, extra_bytes = struct.unpack_from("<HH", header, 26)
        member = header[30:30 + name_bytes].decode("ascii")
        require(member == source["member_name"], "Changed ZIP member name")
        start = 30 + name_bytes + extra_bytes
        packed = source["member_compressed_bytes"]
        stop = start + packed - 1
        state["exact_member_body_range"] = [start, stop]
        require(stop < source["object_bytes"], "Compressed member extends outside the archive")
        cutoff = time.monotonic() + DEADLINE_SECONDS
        while state["compressed_bytes_received"] < packed:
            if state["body_requests"] >= 7 or time.monotonic() >= cutoff:
                raise TimeoutError("Official date member stalled within the retry bound")
            state["body_requests"] += 1
            try:
                first = start + state["compressed_bytes_received"]
                with exact_range(session, source, first, stop) as response:
                    for raw in response.iter_content(BUFFER):
                        require(len(raw) <= packed - state["compressed_bytes_received"],
                                "Received more than the declared member")
                        state["compressed_bytes_received"] += len(raw)
                        yield raw
                        if time.monotonic() >= cutoff:
                            raise TimeoutError("Official date member exceeded the wall-clock bound")
            except (ValueError, requests.RequestException) as error:
                state["range_retry_errors"].append(type(error).__name__)
            if state["compressed_bytes_received"] < packed:
                time.sleep(.5)


class VerifiedInflate(io.RawIOBase):
    """Expose Deflate data to CSV without buffering the daily plaintext."""

    def __init__(self, raw, size, crc):
        self.raw = iter(raw)
        self.size = size
        self.crc = crc
        self.total = 0
        self.checksum = 0
        self.ready = b""
        self.pending = b""
        self.decoder = zlib.decompressobj(-zlib.MAX_WBITS)

    def readable(self):
        return True

    def readinto(self, target):
        while not self.ready:
            if not self.pending:
                self.pending = next(self.raw, None)
                if self.pending is None:
                    require(self.decoder.eof and self.total == self.size and self.checksum == self.crc,
                            "Deflate EOF, uncompressed length, or member CRC failed")
                    return 0
            self.ready = self.decoder.decompress(self.pending, OUTPUT_BUFFER)
            self.pending = self.decoder.unconsumed_tail
            self.total += len(self.ready)
            self.checksum = zlib.crc32(self.ready, self.checksum)
            require(self.total <= self.size and not self.decoder.unused_data,
                    "Wrong decoded length or unexplained member bytes")
        count = min(len(self.ready), len(target))
        target[:count] = self.ready[:count]
        self.ready = self.ready[count:]
        return count


def vessel_class(code):
    if 70 <= code <= 89:
        return "cargo_or_tanker"
    if 20 <= code <= 99:
        return "other_typed"
    return "unknown_or_untyped"


def select_local(data, scenes):
    stream = csv.reader(data, strict=True)
    header = next(stream)
    cols = {name: header.index(name) for name in ("MMSI","BaseDateTime","LAT","LON","SOG","VesselType")}
    subsets = [defaultdict(list) for _ in scenes]
    time_ranges = []
    for _, outline, _, _, times in scenes:
        west, south, east, north = outline.bounds
        left = (times[1] - pd.Timedelta(seconds=180)).ceil("s").strftime("%Y-%m-%dT%H:%M:%S")
        right = (times[1] + pd.Timedelta(seconds=180)).floor("s").strftime("%Y-%m-%dT%H:%M:%S")
        time_ranges.append((left, right, west - .018, south - .018, east + .018, north + .018))
    rows, kept, nonvessel, invalid, outside_day = 0, [0] * len(scenes), [0] * len(scenes), 0, 0
    for row in stream:
        rows += 1
        require(len(row) == len(header), f"Record {rows} differs from the declared CSV width")
        stamp = row[cols["BaseDateTime"]]
        if not stamp.startswith(DAY + "T") or len(stamp) not in (19, 20):
            outside_day += 1
            continue
        stamp = stamp[:19]
        for i, (left, right, west, south, east, north) in enumerate(time_ranges):
            if not left <= stamp <= right:
                continue
            try:
                lon, lat = float(row[cols["LON"]]), float(row[cols["LAT"]])
            except ValueError:
                invalid += 1
                continue
            if not (west <= lon <= east and south <= lat <= north):
                continue
            kept[i] += 1
            require(kept[i] <= LOCAL_ROW_CAP, "The retained row safety bound was exceeded")
            mmsi = row[cols["MMSI"]]
            if len(mmsi) != 9 or not mmsi.isascii() or not mmsi.isdecimal() or mmsi[0] not in "234567":
                nonvessel[i] += 1
                continue
            field = row[cols["VesselType"]]
            code = int(field) if field.isascii() and field.isdecimal() else 0
            value = row[cols["SOG"]]
            try:
                speed = float(value)
            except ValueError:
                speed = None
            if speed is not None and not (0 <= speed <= 102.2):
                speed = None
            timestamp = pd.Timestamp(datetime.fromisoformat(stamp), tz="UTC")
            subsets[i][mmsi].append((timestamp, lon, lat, code, speed))
    require(outside_day == 0, "Archive contains unrecognized timestamps or another date")
    return subsets, dict(csv_rows=rows, expanded_scope_rows=kept,
                         excluded_non_ship_station_rows=nonvessel, invalid_local_coordinates=invalid,
                         unrecognized_timestamp_or_outside_day_rows=outside_day)


def evaluate(groups, outline, modeled, project, clock):
    start, center, end = clock
    roles = {key: {} for key in TYPES}
    conflicts = 0

    def record(key, identity, lon, lat, speed):
        if not outline.covers(Point(lon, lat)):
            return
        water = None
        if modeled is not None:
            x, y = project.transform(lon, lat)
            water = modeled.covers(Point(x, y))
        roles[key][identity] = (water, speed is not None and 1 <= speed <= 50)

    classes = {}
    for identity, reports in groups.items():
        identified = {r[3] // 10 for r in reports if 20 <= r[3] <= 99}
        same_time = defaultdict(list)
        for item in reports:
            same_time[item[0]].append(item)
        if len(identified) > 1 or any(len({r[1:3] for r in same}) > 1 for same in same_time.values()):
            conflicts += 1
            continue
        classes[identity] = vessel_class(next(iter(identified), 0) * 10)
        clean = []
        for stamp, batch in sorted(same_time.items()):
            speeds = {r[4] for r in batch if r[4] is not None}
            clean.append((stamp, batch[0][1], batch[0][2], next(iter(speeds)) if len(speeds) == 1 else None))
        contained = [r for r in clean if outline.covers(Point(r[1], r[2]))]
        for key, candidates in (
            ("direct_interval", [r for r in contained if start <= r[0] <= end]),
            ("nearest_30s", [r for r in contained if abs(r[0] - center) <= pd.Timedelta(seconds=30)]),
        ):
            if candidates:
                chosen = min(candidates, key=lambda r: (abs(r[0] - center), r[0]))
                record(key, identity, *chosen[1:])
        before = [r for r in clean if r[0] < center]
        after = [r for r in clean if center < r[0]]
        if not (before and after):
            continue
        a, b = before[-1], after[0]
        dt_a, dt_b = (center - a[0]).value / 1e9, (b[0] - center).value / 1e9
        if max(dt_a, dt_b) > 120:
            continue
        azimuth, _, distance = GEOD.inv(a[1], a[2], b[1], b[2])
        speed = distance / (dt_a + dt_b) * 3600 / 1852
        if not isfinite(speed) or speed > 50:
            continue
        lon, lat, _ = GEOD.fwd(a[1], a[2], azimuth, distance * dt_a / (dt_a + dt_b))
        record("bracket_120s", identity, lon, lat, speed)
        if max(dt_a, dt_b) <= 60:
            record("bracket_60s", identity, lon, lat, speed)

    found = {name: {i for i, (water, _) in values.items() if water} for name, values in roles.items()}
    tight = set().union(*(found[k] for k in TYPES[:3]))
    moved = {i for k in TYPES[:3] for i, (water, motion) in roles[k].items() if water and motion}
    tight_footprint = set().union(*(roles[k] for k in TYPES[:3]))
    return dict(
        by_role={name: dict(in_footprint=len(values), modeled_common_water=len(found[name]) if modeled is not None else None,
                            speed_ge_1_kn=sum(bool(water and motion) for water, motion in values.values())
                            if modeled is not None else None)
                 for name, values in roles.items()},
        distinct_tight_footprint=len(tight_footprint),
        distinct_tight_footprint_vessel_type_groups=dict(Counter(classes[item] for item in tight_footprint)),
        distinct_tight_common_water=len(tight) if modeled is not None else None,
        distinct_moving_evidence_tight=len(tight & moved) if modeled is not None else None,
        distinct_any_common_water=len(set().union(*found.values())) if modeled is not None else None,
        distinct_tight_vessel_type_groups=dict(Counter(classes[item] for item in tight)) if modeled is not None else None,
        class_or_duplicate_position_conflicts=conflicts,
    )


def get_scene(known, shore):
    (state, outline, modeled, project), planned = admit.capella.assess(
        known["port"], known["stem"], shore, staged_input=True)
    for key in ("etag", "pvp_utc", "modeled_water_centers", "modeled_water_area_km2", "modeled_max_hann_fwhm_m"):
        require(state[key] == known[key], f"Previously fixed acquisition {key} changed")
    offsets = np.ascontiguousarray(planned["offsets"], dtype="<i8")
    require(len(offsets) == known["planned_range_count"]
            and state["planned_signal_bytes"] // len(offsets) == known["planned_range_bytes_each"]
            and sha256(offsets.tobytes()).hexdigest() == known["planned_exact_offsets_sha256"],
            "Previously fixed acquisition intervals changed")
    return state, outline, modeled, project, tuple(pd.Timestamp(t) for t in state["pvp_utc"])


def get_outline(known):
    """Use the authentic STAC overlap and the already verified historical clock."""
    stems = (known["stem"], known["stem"].replace("_CPHD_", "_GEC_"))
    with requests.Session() as session:
        session.trust_env = False
        records = []
        for stem in stems:
            url = admit.capella.url(stem)
            with session.get(url, headers={"Accept-Encoding":"identity"}, stream=True,
                             timeout=(9, 15), allow_redirects=False) as req:
                req.raise_for_status()
                data = req.raw.read(337921)
            require(len(data) <= 337920, "Official STAC exceeds metadata bound")
            records.append(json.loads(data))
    cp, gec = records
    require(cp["properties"]["capella:collect_id"] == gec["properties"]["capella:collect_id"],
            "Official STAC records disagree on the acquisition")
    outline = shape(cp["geometry"]).intersection(shape(gec["geometry"]))
    require(not outline.is_empty and outline.is_valid, "Official STAC overlap geometry is invalid")
    return known, outline, None, None, tuple(pd.Timestamp(t) for t in known["pvp_utc"])


def load_shore(receipt):
    """Retry only the affected public geometry page on transport timeout."""
    portal = admit.portal

    def recovered_portal(**params):
        for attempt in range(3):
            try:
                return portal(**params)
            except (requests.RequestException, HTTPError) as error:
                receipt.append(type(error).__name__)
                if attempt == 2:
                    raise
                time.sleep(.75)

    admit.portal = recovered_portal
    try:
        return admit.usgs_water()
    finally:
        admit.portal = portal


def audit(outline_only=False):
    anchor = (HERE.parent / "noaa_full_ais_access" / "result.json").read_bytes()
    scene_lock = (OLD / "aug11_replay.json").read_bytes()
    source = json.loads(anchor)["national_daily_points"]
    previous = [row for row in json.loads(scene_lock)["case_results"] if DAY in row["pvp_utc"][0]]
    require(len(previous) == 2, "Expected the same two previously fixed scenes")
    admit.capella.CENSUS["Charleston"] = 32617
    receipt = dict(member=source["member_name"], archive=source["url"], etag=source["etag"],
                   maximum_compressed_body_bytes=source["member_compressed_bytes"],
                   compressed_bytes_received=0, body_requests=0, range_retry_errors=[])
    result = dict(source_metadata_receipt_sha256=sha256(anchor).hexdigest(),
                  scene_lock_sha256=sha256(scene_lock).hexdigest(), transport=receipt,
                  radar_signal_bytes_read=0, public_reference_rows_written=0,
                  initial_public_geometry_attempt="USGS geometry page read timeout before any AIS member bytes",
                  scoring_geometry="official CPHD and GEC STAC overlap with prior verified clock" if outline_only
                                   else "recomputed USGS water and common Capella sampling support",
                  public_geometry_transport_retries=[],
                  formal_confirmation_scored=False)
    start = time.monotonic()
    try:
        with ThreadPoolExecutor(3) as pool:
            if outline_only:
                jobs = [pool.submit(get_outline, scene) for scene in previous]
            else:
                shore = pool.submit(load_shore, result["public_geometry_transport_retries"])
                jobs = [pool.submit(get_scene, scene, shore) for scene in previous]
            scenes = [job.result() for job in jobs]
        print("Both public scene outlines ready", flush=True)
        csv.field_size_limit(65_536)
        raw = VerifiedInflate(blocks(source, receipt), source["member_uncompressed_bytes"],
                              int(source["member_crc32"], 16))
        with io.TextIOWrapper(io.BufferedReader(raw, buffer_size=BUFFER), encoding="utf-8-sig", newline="") as payload:
            groups, stats = select_local(payload, scenes)
        receipt.update(stats, uncompressed_bytes_verified=raw.total, verified_crc32=f"{raw.checksum:08x}",
                       accepted_entire_member=True)
        result["case_results"] = []
        for i, ((state, outline, modeled, project, clock), grouped) in enumerate(zip(scenes, groups, strict=True)):
            found = evaluate(grouped, outline, modeled, project, clock)
            found["expanded_scope_rows"] = stats["expanded_scope_rows"][i]
            found["excluded_non_ship_station_rows"] = stats["excluded_non_ship_station_rows"][i]
            keys = ("pvp_utc", "stem", "modeled_water_centers", "modeled_water_area_km2",
                    "modeled_max_hann_fwhm_m", "phase_metadata_bytes")
            result["case_results"].append(dict(
                {k: state[k] for k in keys if not outline_only or k in ("pvp_utc", "stem")}, counts=found,
                footprint_may_meet_four_refs=found["distinct_tight_footprint"] >= 4,
                proposal_admission=None if outline_only else found["distinct_tight_common_water"] >= 4
                                  and state["modeled_max_hann_fwhm_m"] <= 24))
    except (AssertionError, ValueError, OSError, requests.RequestException, HTTPError, UnicodeError, zlib.error, csv.Error) as error:
        detail = str(error)[:150] if isinstance(error, (AssertionError, TimeoutError)) else ""
        if type(error) is ValueError and str(error).startswith(("Official ", "Previously ", "Archive ", "Record ", "Deflate ")):
            detail = str(error)[:150]
        result["terminal"] = dict(type=type(error).__name__, reason=detail)
    receipt["elapsed_seconds"] = round(time.monotonic() - start, 3)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--outline-only", action="store_true")
    flags = cli.parse_args()
    summary = audit(flags.outline_only)
    output = "outline_result.json" if flags.outline_only else "result.json"
    with (HERE / output).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps(summary, allow_nan=False), flush=True)
    sys.exit("terminal" in summary)
