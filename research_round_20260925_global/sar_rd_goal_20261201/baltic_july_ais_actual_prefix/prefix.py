"""Read a bounded, certified-byte prefix of one public Danish AIS day in memory."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct
from threading import Event, Lock, local
from time import monotonic
import zlib

import requests
from shapely.geometry import Point, Polygon

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "baltic_july_ais_alternatives" / "order_check.json"
URL = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/aisdk-2025-07-24.zip"
SIZE = 789080305
ETAG = '"5a9030edd69f76f2a4779836f5aa4659-95"'
CHUNK = 512 * 1024
CAP = 180 * 1024**2
WORKERS = 12
TIME_LIMIT_SECONDS = 600
CIVIL = (
    "cargo", "tanker", "passenger", "fishing", "tug", "towing", "pleasure",
    "sailing", "high speed craft", "pilot", "dredging", "port tender",
    "anti-pollution", "diving", "wing in ground",
)
SCOPES = ("direct", "nearest30", "nearest60", "window180")


@dataclass
class Transfer:
    until: float
    stop: Event = field(default_factory=Event)
    gate: Lock = field(default_factory=Lock)
    per_thread: local = field(default_factory=local)
    requests: int = 0
    aligned_full_chunks: int = 0
    validated_body_bytes: int = 0
    recovery_requests: int = 0

    def span(self, first):
        buf = bytearray()
        last = first + CHUNK - 1
        if last >= CAP or first % CHUNK:
            raise ValueError("The requested archive extent lies outside the fixed prefix")
        if not hasattr(self.per_thread, "session"):
            self.per_thread.session = requests.Session()
            self.per_thread.session.trust_env = False
        for attempt in range(3):
            if len(buf) == CHUNK:
                break
            if self.stop.is_set() or monotonic() >= self.until:
                break
            offset = first + len(buf)
            segment = f"{offset}-{last}"
            headers = {"Range": "bytes=" + segment, "If-Match": ETAG, "Accept-Encoding": "identity"}
            with self.gate:
                self.requests += 1
                self.recovery_requests += int(attempt > 0)
            try:
                with self.per_thread.session.get(URL, headers=headers, stream=True, timeout=(5, 10),
                                                 allow_redirects=False, params={"research_range": segment}) as reply:
                    if (reply.status_code, reply.headers.get("Content-Range"), reply.headers.get("ETag"),
                            reply.headers.get("Content-Length")) != (
                            206, f"bytes {segment}/{SIZE}", ETAG, str(last-offset+1)):
                        continue
                    for block in reply.iter_content(16 * 1024):
                        if len(buf) + len(block) > CHUNK:
                            raise ValueError("Range body crossed its validated extent")
                        buf.extend(block)
                        with self.gate:
                            self.validated_body_bytes += len(block)
                        if len(buf) == CHUNK or self.stop.is_set() or monotonic() >= self.until:
                            break
            except requests.RequestException:
                continue
        if len(buf) != CHUNK:
            raise TimeoutError(f"Aligned span at {first} received {len(buf)}/{CHUNK} validated bytes")
        with self.gate:
            self.aligned_full_chunks += 1
        return bytes(buf)


def open_member(first):
    if first[:4] != b"PK\x03\x04" or struct.unpack_from("<H", first, 8)[0] != 8:
        raise ValueError("Expected a DEFLATE ZIP local header")
    a,b = struct.unpack_from("<HH", first, 26)
    name = first[30:30+a].decode("utf-8")
    if name != "aisdk-2025-07-24.csv":
        raise ValueError("Unexpected ZIP member name")
    return first[30+a+b:]


class Counts:
    def __init__(self, prior):
        self.footprint = Polygon(prior["coordinates_lon_lat"])
        self.bounds = self.footprint.bounds
        parse = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
        self.start = parse(prior["range_utc"]["BeginningDateTime"])
        self.end = parse(prior["range_utc"]["EndingDateTime"])
        self.center = self.start + (self.end - self.start) / 2
        self.write_through = self.center + timedelta(seconds=360)
        self.low = (self.center - timedelta(seconds=181)).strftime("%H:%M:%S").encode()
        self.high = (self.center + timedelta(seconds=181)).strftime("%H:%M:%S").encode()
        self.latest = self.earliest = self.last = self.columns = None
        self.tail = b""
        self.compressed = 0
        self.uncompressed = 0
        self.total_lines = 0
        self.malformed = 0
        self.time_reversals = 0
        self.valid_timestamps = 0
        self.all_point_rows = dict.fromkeys(SCOPES, 0)
        self.nominal_rows = dict.fromkeys(SCOPES, 0)
        self.nominal_usable = {x: set() for x in SCOPES}
        self.civil_usable = {x: set() for x in SCOPES}
        self.before = set()
        self.after = set()
        self.civil_before = set()
        self.civil_after = set()
        self.process_sha256 = sha256()
        self.decoder = zlib.decompressobj(-15)

    def block(self, packet):
        self.process_sha256.update(packet)
        body = open_member(packet) if self.compressed == 0 else packet
        self.compressed += len(packet)
        plain = self.decoder.decompress(body, 16 * 1024**2)
        if self.decoder.unconsumed_tail:
            raise ValueError("Inflated output exceeded a bounded per-chunk limit")
        self.uncompressed += len(plain)
        lines = (self.tail + plain).split(b"\n")
        self.tail = lines.pop()
        if self.columns is None and lines:
            headings = next(csv.reader([lines.pop(0).decode("utf-8-sig").strip()]))
            self.columns = [headings.index(x) for x in
                            ("# Timestamp", "Type of mobile", "MMSI", "Latitude", "Longitude", "Ship type")]
        for raw in lines:
            self.total_lines += 1
            date = raw[:10]
            when = raw[11:19]
            if date != b"24/07/2025" or len(when) != 8 or raw[19:20] != b",":
                self.malformed += 1
                continue
            self.valid_timestamps += 1
            if self.last is None:
                self.earliest = self.latest = when
            else:
                self.time_reversals += when < self.last
                self.earliest = min(when, self.earliest)
                self.latest = max(when, self.latest)
            self.last = when
            if self.low <= when <= self.high:
                self.associate(raw)

    def associate(self, raw):
        try:
            row = next(csv.reader([raw.decode("utf-8").strip()]))
            stamp, mobile, identity, lat, lon, ship_type = (row[i] for i in self.columns)
            utc = datetime.strptime(stamp, "%d/%m/%Y %H:%M:%S").replace(tzinfo=timezone.utc)
            x,y = float(lon),float(lat)
        except (ValueError, IndexError, UnicodeError, csv.Error):
            return
        if not -180 < x < 180 or not -90 < y < 90:
            return
        lag = (utc - self.center).total_seconds()
        flags = {
            "direct": self.start <= utc <= self.end,
            "nearest30": abs(lag) <= 30,
            "nearest60": abs(lag) <= 60,
            "window180": abs(lag) <= 180,
        }
        west,south,east,north = self.bounds
        inside = west <= x <= east and south <= y <= north and self.footprint.covers(Point(x,y))
        typed = mobile.strip().lower() in ("class a", "class b") and identity.isdigit() and len(identity) == 9
        civil = typed and ship_type.strip().lower().startswith(CIVIL)
        for scope, keep in flags.items():
            if not keep:
                continue
            self.all_point_rows[scope] += 1
            if inside:
                self.nominal_rows[scope] += 1
                if typed:
                    self.nominal_usable[scope].add(identity)
                if civil:
                    self.civil_usable[scope].add(identity)
        if inside and typed:
            if -60 <= lag < 0:
                self.before.add(identity)
                if civil:
                    self.civil_before.add(identity)
            if 0 < lag <= 60:
                self.after.add(identity)
                if civil:
                    self.civil_after.add(identity)

    def reached(self):
        return self.latest is not None and self.last >= self.write_through.strftime("%H:%M:%S").encode()

    def result(self):
        display = lambda b: None if b is None else "2025-07-24T" + b.decode("ascii") + "Z"
        return dict(prefix_bytes_inflated=self.compressed, decompressed_bytes=self.uncompressed,
                    complete_lines=self.total_lines, validated_date_and_timestamp_lines=self.valid_timestamps,
                    malformed_or_other_day_lines=self.malformed, timestamp_reversals=self.time_reversals,
                    earliest_reported_time=display(self.earliest), latest_reported_time=display(self.latest),
                    last_reported_time=display(self.last), member_inflater_eof=self.decoder.eof,
                    full_member_crc_verified=False, order_globally_guaranteed=False,
                    accepted_prefix_sha256=self.process_sha256.hexdigest(),
                    acquisition_midpoint=self.center.isoformat(), post_window_target=self.write_through.isoformat(),
                    all_geographically_valid_rows=self.all_point_rows, nominal_footprint_valid_rows=self.nominal_rows,
                    nominal_distinct_class_a_or_b_mmsi={k:len(v) for k,v in self.nominal_usable.items()},
                    nominal_distinct_explicit_civil_mmsi={k:len(v) for k,v in self.civil_usable.items()},
                    both_sides_60s_in_nominal_footprint=len(self.before & self.after),
                    both_sides_60s_explicit_civil_in_nominal_footprint=len(self.civil_before & self.civil_after))


def run():
    previous = json.loads(PRIOR.read_bytes())
    if previous["official_ZIP_prefix"]["etag"] != ETAG:
        raise ValueError("Current transfer version differs from the verified first-prefix receipt")
    count = Counts(previous["nominal_CMR"])
    start = monotonic()
    transport = Transfer(start + TIME_LIMIT_SECONDS)
    reason = "accepted_prefix_cap"
    next_start = WORKERS * CHUNK
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = {first:pool.submit(transport.span, first) for first in range(0, next_start, CHUNK)}
        try:
            for first in range(0, CAP, CHUNK):
                remain = transport.until - monotonic()
                if remain <= 0:
                    reason = "time_limit"
                    break
                count.block(pending.pop(first).result(timeout=remain))
                if count.compressed % (8 * 1024**2) == 0:
                    print(f"prefix={count.compressed} last={count.last!r} elapsed={monotonic()-start:.1f}", flush=True)
                if count.reached():
                    reason = "observed_post_window_target"
                    break
                if next_start < CAP:
                    pending[next_start] = pool.submit(transport.span, next_start)
                    next_start += CHUNK
        except (TimeoutError, ValueError, zlib.error) as error:
            reason = f"{type(error).__name__}: {error}"
        finally:
            transport.stop.set()
            for future in pending.values():
                future.cancel()
    return dict(prior_order_receipt_sha256=sha256(PRIOR.read_bytes()).hexdigest(),
                granule=previous["granule"], footprint_role="nominal parent L0 only",
                url=URL, etag=ETAG, object_bytes=SIZE, status=reason,
                seconds=round(monotonic()-start, 3), transfer=dict(
                    exact_ranges_received=transport.aligned_full_chunks,
                    validated_body_bytes=transport.validated_body_bytes,
                    scheduled_upper_bytes=next_start, accepted_cap_bytes=CAP,
                    requests=transport.requests, resumed_requests=transport.recovery_requests,
                    range_bytes=CHUNK, worker_count=WORKERS, total_time_limit_seconds=TIME_LIMIT_SECONDS),
                observation=count.result(), radar_io_bytes=0, saved_individual_rows=0,
                official_confirmation_scored=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"result.json")
    args = parser.parse_args()
    result = run()
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result), flush=True)

