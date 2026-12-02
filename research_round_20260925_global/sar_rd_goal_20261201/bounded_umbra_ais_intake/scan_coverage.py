"""Recompute the prospective, aggregate-only public AIS availability check."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
from io import BytesIO, RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET, StringIO
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq
import requests
from shapely.geometry import Point, shape


RECEIPT = Path(__file__).with_name("coverage.json")
WINDOW_SECONDS = 180
BOUND_PADDING_DEG = 0.018
MAX_AIS_BYTES = 8 * 1024**2


class RangedZip(RawIOBase):
    def __init__(self, session, url, size):
        self.session = session
        self.url = url
        self.size = size
        self.position = self.body_bytes = self.requests = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        position = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence] + offset
        if not 0 <= position <= self.size:
            raise ValueError("Invalid ZIP offset")
        self.position = position
        return position

    def read(self, length=-1):
        start = self.position
        end = self.size if length < 0 else min(self.size, start + length)
        requested = end - start
        if not requested:
            return b""
        if self.body_bytes + requested > MAX_AIS_BYTES:
            raise ValueError("AIS transfer would exceed 8 MiB")
        byte_range = f"{start}-{end - 1}"
        headers = {"Range": f"bytes={byte_range}", "Accept-Encoding": "identity"}
        with self.session.get(self.url, params={"range_key": byte_range}, headers=headers,
                              stream=True, timeout=(10, 25), allow_redirects=False) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {byte_range}/{self.size}":
                raise ValueError("Unexpected ZIP range response")
            body = response.raw.read(requested)
        if len(body) != requested:
            raise ValueError("Incomplete ZIP range response")
        self.position = end
        self.body_bytes += requested
        self.requests += 1
        return body


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def geometry_and_clock(session, case):
    with session.get(case["stac"], stream=True, timeout=(7, 12)) as response:
        response.raise_for_status()
        body = response.raw.read(70_001)
    if len(body) > 70_000:
        raise ValueError("STAC metadata exceeds expected size")
    item = json.loads(body)
    start, center, end = (timestamp(case[key]) for key in ("start", "center", "end"))
    expected_keys = ("start_datetime", "datetime", "end_datetime")
    if tuple(timestamp(item["properties"][key]) for key in expected_keys) != (start, center, end):
        raise ValueError("Published nominal STAC clock changed")
    polygon = shape(item["geometry"])
    if not polygon.is_valid or not polygon.area:
        raise ValueError("Invalid STAC geometry")
    return polygon, start, center, end


def civilian_group(code):
    if code in (30, 31, 32, 52):
        return "tow_fishing"
    if 60 <= code <= 89:
        return str(code // 10)
    return None


def aggregate(rows, geometry):
    polygon, start, center, end = geometry
    groups = defaultdict(list)
    for craft, time, x, y, code in rows:
        group = civilian_group(code)
        if group:
            groups[craft].append((time, (x, y), group))
    counts = dict(direct_nominal_interval=0, direct_within_30s=0,
                  bracket_30s=0, bracket_60s=0, bracket_120s=0)
    for observations in groups.values():
        if len({group for _, _, group in observations}) != 1:
            continue
        by_time = defaultdict(set)
        for time, point, _ in observations:
            by_time[time].add(point)
        if any(len(positions) != 1 for positions in by_time.values()):
            continue
        samples = sorted((time, next(iter(positions))) for time, positions in by_time.items())
        if any(start <= time <= end and polygon.covers(Point(point)) for time, point in samples):
            counts["direct_nominal_interval"] += 1
        if any(abs((time - center).total_seconds()) <= 30 and polygon.covers(Point(point))
               for time, point in samples):
            counts["direct_within_30s"] += 1
        before = [(time, point) for time, point in samples if time < center]
        after = [(time, point) for time, point in samples if center < time]
        if not before or not after:
            continue
        a_time, a_point = before[-1]
        b_time, b_point = after[0]
        fraction = (center - a_time).total_seconds() / (b_time - a_time).total_seconds()
        position = Point(*(a + fraction * (b - a) for a, b in zip(a_point, b_point)))
        if not polygon.covers(position):
            continue
        greatest_offset = max((center - a_time).total_seconds(), (b_time - center).total_seconds())
        for seconds in (30, 60, 120):
            if greatest_offset <= seconds:
                counts[f"bracket_{seconds}s"] += 1
    return counts


def domain(geometry):
    polygon, _, center, _ = geometry
    west, south, east, north = polygon.bounds
    pad = BOUND_PADDING_DEG
    window = timedelta(seconds=WINDOW_SECONDS)
    return center - window, center + window, west - pad, south - pad, east + pad, north + pad


def zenodo_counts(archive, case, geometry):
    ref = case["reference"]
    entry = archive.getinfo(ref["member"])
    if entry.CRC != int(ref["zip_crc32"], 16) or entry.compress_size != ref["compressed_bytes"]:
        raise ValueError("Published ZIP member changed")
    frame = pq.read_table(BytesIO(archive.read(entry)),
                          columns=["mmsi", "timestamp", "lon", "lat", "vessel_type", "source_file"]).to_pandas()
    day = case["center"][:10]
    if len(frame) != ref["complete_member_rows"] or set(frame.source_file) != {f"ais-{day}.csv.zst"}:
        raise ValueError("Published Parquet member provenance changed")
    t = pd.to_datetime(frame.timestamp, utc=True)
    start, end, west, south, east, north = domain(geometry)
    take = t.between(start, end) & frame.lon.between(west, east) & frame.lat.between(south, north)
    use = frame[take]
    rows = zip(use.mmsi, t[take], use.lon, use.lat, use.vessel_type, strict=True)
    return aggregate(rows, geometry)


def pmel_counts(archive, case, geometry):
    start, end, west, south, east, north = domain(geometry)
    utc = lambda d: d.isoformat().replace("+00:00", "Z")
    query = (f"MMSI,time,Lat,Lon,VesselType&time>={utc(start)}&time<={utc(end)}"
             f"&Lat>={south:.7f}&Lat<={north:.7f}&Lon>={west:.7f}&Lon<={east:.7f}")
    url = archive + "?" + quote(query, safe=",&=:-")
    with requests.get(url, stream=True, timeout=(8, 25)) as response:
        body = response.raw.read(800_001)
        status = response.status_code
    if len(body) > 800_000:
        raise ValueError("PMEL subset exceeded its body cap")
    if status == 404 and b"no matching results" in body.lower():
        return aggregate([], geometry), 0
    if status != 200:
        raise ValueError(f"Unexpected PMEL status {status}")
    if body.startswith(b"\x1f\x8b"):
        body = gzip.GzipFile(fileobj=BytesIO(body)).read(800_001)
        if len(body) > 800_000:
            raise ValueError("Decoded PMEL subset exceeded its cap")
    values = csv.reader(StringIO(body.decode("utf-8")))
    if next(values) != ["MMSI", "time", "Lat", "Lon", "VesselType"]:
        raise ValueError("Unexpected PMEL subset columns")
    next(values)
    rows = [(i, timestamp(t), float(x), float(y), 0 if c in ("", "NaN") else int(float(c)))
            for i, t, y, x, c in values]
    return aggregate(rows, geometry), len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", choices=["zenodo", "pmel"], required=True)
    args = parser.parse_args()
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    archive_meta = receipt["zenodo_zip"]
    with requests.Session() as session:
        session.trust_env = False
        if args.archive == "zenodo":
            reader = RangedZip(session, archive_meta["url"], archive_meta["total_bytes"])
            with ZipFile(reader) as archive:
                for case in receipt["cases"]:
                    if case["reference"]["type"] != "processed_cargo_and_tanker":
                        continue
                    geometry = geometry_and_clock(session, case)
                    counts = zenodo_counts(archive, case, geometry)
                    print(case["place"], case["center"], json.dumps(counts), counts == case["observed"])
            print("Archive body bytes", reader.body_bytes, "HTTP ranges", reader.requests)
        else:
            for case in receipt["cases"]:
                if case["reference"]["type"] == "processed_cargo_and_tanker":
                    continue
                geometry = geometry_and_clock(session, case)
                counts, n_rows = pmel_counts(receipt["pmel_archive"], case, geometry)
                print(case["place"], case["center"], n_rows, json.dumps(counts), counts == case["observed"])


if __name__ == "__main__":
    main()

