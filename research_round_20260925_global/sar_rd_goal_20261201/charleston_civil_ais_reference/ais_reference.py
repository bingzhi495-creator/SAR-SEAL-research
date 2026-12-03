"""Return independent Charleston reference points in memory and an aggregate receipt."""

from collections import defaultdict
from dataclasses import dataclass, field
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from typing import Optional
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq
from pyproj import Geod
import requests
from shapely.geometry import Point, shape


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bounded_umbra_ais_intake"))
from scan_coverage import RangedZip


BASE = "https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/"
DAY = BASE + "capella-open-data-2024/capella-open-data-2024-09/capella-open-data-2024-09-06/"
CPHD = "CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519"
GEC = CPHD.replace("_CPHD_", "_GEC_")
COLLECTION = "https://zenodo.org/api/records/22169952"
ARCHIVE = COLLECTION + "/files/national_port_ais_2024.zip/content"
ARCHIVE_SIZE = 521_436_964
MEMBER = "year=2024/month=09/pings_2024-09-06.parquet"
MEMBER_BYTES = 1_555_738
CRC = 0x00AAC4E4
RAW_NOAA_DAY = "ais-2024-09-06.csv.zst"
DAY_ROWS = 158_977
TX_CLOCK = ("2024-09-06T14:25:01.110229459Z", "2024-09-06T14:25:10.092262428Z",
            "2024-09-06T14:25:19.074133525Z")
COMMON_AREA_KM2 = 42.61946367041779
MAX_ARCHIVE_BYTES = 2 * 1024**2
GEOD = Geod(ellps="WGS84")
ARM_NAMES = ("direct_interval", "nearest_30s", "bracket_60s", "bracket_120s")


@dataclass(frozen=True)
class PointReference:
    """Private ephemeral reference and scene-local ordinal, never returned by the CLI."""

    lon: float = field(repr=False)
    lat: float = field(repr=False)
    dt_before_s: float
    dt_after_s: float
    speed_kn: Optional[float]
    reference_index: int


@dataclass(frozen=True)
class Ping:
    time: pd.Timestamp
    lon: float = field(repr=False)
    lat: float = field(repr=False)
    vessel_type: int
    sog: Optional[float]


class OneDayZip(RangedZip):
    def read(self, length=-1):
        remaining = self.size - self.position
        requested = remaining if length < 0 else min(length, remaining)
        if self.body_bytes + requested > MAX_ARCHIVE_BYTES:
            raise ValueError("Charleston AIS transfer would exceed 2 MiB")
        return super().read(length)


def geometry(session):
    def read(stem):
        url = f"{DAY}{stem}/{stem}.json"
        with session.get(url, stream=True, timeout=(8, 18),
                         headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            content = response.raw.read(28001)
        if len(content) > 28000:
            raise ValueError("public STAC response exceeds metadata cap")
        return json.loads(content)

    cp, gec = read(CPHD), read(GEC)
    if cp["properties"]["capella:collect_id"] != gec["properties"]["capella:collect_id"]:
        raise ValueError("CPHD and GEC have conflicting public collect identifiers")
    intersection = shape(cp["geometry"]).intersection(shape(gec["geometry"]))
    area = abs(GEOD.geometry_area_perimeter(intersection)[0]) / 1e6
    if not intersection.is_valid or abs(area - COMMON_AREA_KM2) > 1e-5:
        raise ValueError("published common footprint differs from the verified scope")
    return intersection


def read_ais(session):
    ranges = OneDayZip(session, ARCHIVE, ARCHIVE_SIZE)
    with ZipFile(ranges) as archive:
        member = archive.getinfo(MEMBER)
        if member.CRC != CRC or member.compress_size != MEMBER_BYTES:
            raise ValueError("the fixed public day member differs from the verified receipt")
        parquet = pq.ParquetFile(BytesIO(archive.read(member)))
        names = set(parquet.schema_arrow.names)
        speed = next((name for name in ("sog", "SOG", "sog_knots", "speed_kn", "speed_over_ground")
                      if name in names), None)
        columns = ["mmsi", "timestamp", "lon", "lat", "vessel_type", "source_file"]
        frame = parquet.read(columns=columns + ([speed] if speed else [])).to_pandas()
    if len(frame) != DAY_ROWS or set(frame.source_file) != {RAW_NOAA_DAY}:
        raise ValueError("published day member source provenance differs")
    receipt = {"archive": ARCHIVE, "member": MEMBER, "member_crc32": f"{CRC:08x}",
               "complete_member_rows": len(frame), "member_compressed_bytes": MEMBER_BYTES,
               "actual_range_bytes": ranges.body_bytes, "range_requests": ranges.requests,
               "reported_speed_column": speed}
    return frame, speed, receipt


def crop_ais(frame, speed_column, footprint, center):
    west, south, east, north = footprint.bounds
    bounds_pad = 0.018
    seconds = pd.Timedelta(seconds=180)
    frame = frame.copy(deep=False)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    use = frame[frame.timestamp.between(center - seconds, center + seconds)
                & frame.lon.between(west - bounds_pad, east + bounds_pad)
                & frame.lat.between(south - bounds_pad, north + bounds_pad)]
    groups = defaultdict(list)
    fields = ["mmsi", "timestamp", "lon", "lat", "vessel_type"] + ([speed_column] if speed_column else [])
    for ship, time, lon, lat, code, *reported in use[fields].itertuples(index=False, name=None):
        if pd.isna(ship) or pd.isna(code):
            continue
        value = reported[0] if reported and pd.notna(reported[0]) else None
        sog = float(value) if value is not None and 0 <= float(value) <= 102.2 else None
        groups[ship].append(Ping(time, float(lon), float(lat), int(code), sog))
    return groups, len(use)


def stable_pings(rows):
    if len({row.vessel_type // 10 for row in rows}) != 1 or not 70 <= rows[0].vessel_type <= 89:
        return None
    by_time = defaultdict(list)
    for row in rows:
        by_time[row.time].append(row)
    if any(len({(row.lon, row.lat) for row in same_time}) != 1 for same_time in by_time.values()):
        return None
    samples = []
    for time, same_time in sorted(by_time.items()):
        row = same_time[0]
        known_speed = {entry.sog for entry in same_time if entry.sog is not None}
        codes = {entry.vessel_type for entry in same_time}
        code = next(iter(codes)) if len(codes) == 1 else -1
        sog = next(iter(known_speed)) if len(known_speed) == 1 else None
        samples.append(Ping(time, row.lon, row.lat, code, sog))
    return samples


def extract_reference(frame, speed_column, footprint, clock=TX_CLOCK):
    start, center, end = map(pd.Timestamp, clock)
    groups, raw_count = crop_ais(frame, speed_column, footprint, center)
    arms = {name: [] for name in ARM_NAMES}
    motion = {name: defaultdict(int) for name in ("bracket_60s", "bracket_120s")}
    conflicts = 0
    direct_reported_speed = 0
    direct_sog_at_least_1kn = 0
    for index, ship in enumerate(sorted(groups)):
        samples = stable_pings(groups[ship])
        if samples is None:
            conflicts += 1
            continue
        in_footprint = [ping for ping in samples if footprint.covers(Point(ping.lon, ping.lat))]
        for name, pings in (("direct_interval", [ping for ping in in_footprint if start <= ping.time <= end]),
                           ("nearest_30s", [ping for ping in in_footprint if abs((ping.time - center).value) <= 30 * 10**9])):
            if pings:
                nearest = min(pings, key=lambda ping: (abs((ping.time - center).value), ping.time))
                dt = (nearest.time - center).value / 1e9
                arms[name].append(PointReference(nearest.lon, nearest.lat, max(0.0, -dt), max(0.0, dt), nearest.sog, index))
                if name == "nearest_30s" and nearest.sog is not None:
                    direct_reported_speed += 1
                    direct_sog_at_least_1kn += int(nearest.sog >= 1)
        before = [ping for ping in samples if ping.time < center]
        after = [ping for ping in samples if center < ping.time]
        if not before or not after:
            continue
        a, b = before[-1], after[0]
        dt_a, dt_b = (center - a.time).value / 1e9, (b.time - center).value / 1e9
        if max(dt_a, dt_b) > 120:
            continue
        azimuth, _, distance = GEOD.inv(a.lon, a.lat, b.lon, b.lat)
        speed = distance / (dt_a + dt_b) * (3600 / 1852)
        if not math.isfinite(speed):
            continue
        lon, lat, _ = GEOD.fwd(a.lon, a.lat, azimuth, distance * dt_a / (dt_a + dt_b))
        if not footprint.covers(Point(lon, lat)):
            continue
        for seconds in (60, 120):
            if max(dt_a, dt_b) > seconds:
                continue
            name = f"bracket_{seconds}s"
            counters = motion[name]
            counters["geometry_and_class"] += 1
            if speed > 50:
                counters["chord_over_50kn"] += 1
                continue
            arms[name].append(PointReference(lon, lat, dt_a, dt_b, speed, index))
            counters["same_exact_endpoint_type"] += int(a.vessel_type == b.vessel_type and a.vessel_type >= 0)
            counters["chord_at_least_1kn"] += int(speed >= 1)
            if a.sog is not None and b.sog is not None:
                counters["both_reported_sog_available"] += 1
                mean_sog = (a.sog + b.sog) / 2
                agreement = abs(speed - mean_sog) <= max(3, 0.5 * mean_sog)
                counters["chord_agrees_with_sog"] += int(agreement)
                counters["chord_sog_disagreement"] += int(not agreement)
                counters["motion_ge_1kn_all_three"] += int(speed >= 1 and min(a.sog, b.sog) >= 1)
    unique = {name: {point.reference_index for point in rows} for name, rows in arms.items()}
    keys = ("geometry_and_class", "chord_over_50kn", "same_exact_endpoint_type", "chord_at_least_1kn",
            "both_reported_sog_available", "chord_agrees_with_sog", "chord_sog_disagreement", "motion_ge_1kn_all_three")
    receipt = {"expanded_scope_rows": raw_count, "class_or_duplicate_position_conflicts": conflicts,
               "counts": {name: len(rows) for name, rows in arms.items()},
               "distinct_ship_union": len(set().union(*unique.values())),
               "nearest_30s_and_bracket_120s_overlap": len(unique["nearest_30s"] & unique["bracket_120s"]),
               "nearest_30s_reported_sog_available": direct_reported_speed,
               "nearest_30s_reported_sog_at_least_1kn": direct_sog_at_least_1kn,
               "motion_sensitivity": {name: {key: counts[key] for key in keys} for name, counts in motion.items()}}
    return {name: tuple(rows) for name, rows in arms.items()}, receipt


def load_reference():
    """Fetch one known public day member and return anonymous ephemeral arms and receipt."""
    with requests.Session() as session:
        session.trust_env = False
        footprint = geometry(session)
        frame, speed_column, source = read_ais(session)
    arms, summary = extract_reference(frame, speed_column, footprint)
    summary.update({"product": CPHD, "tx_utc": TX_CLOCK, "common_area_km2": COMMON_AREA_KM2,
                    "source": source, "candidate_data_read": False})
    return arms, summary


if __name__ == "__main__":
    _, receipt = load_reference()
    print(json.dumps(receipt, indent=2))
