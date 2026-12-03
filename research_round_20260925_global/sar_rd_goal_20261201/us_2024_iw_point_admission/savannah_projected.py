"""Bounded NOAA projected points for two official ASF Savannah IW acquisitions."""
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import time

import numpy as np
import pyarrow.parquet as pq
import requests
import shapely
from shapely.geometry import Polygon

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
NOAA = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-2024-10-03.parquet"
CASES = {
    "F81F": "S1A_IW_RAW__0SDV_20241003T232958_20241003T233031_055945_06D71D_F81F",
    "6F0B": "S1A_IW_RAW__0SDV_20241003T233023_20241003T233056_055945_06D71D_6F0B",
}
GROUP = 7
COLUMNS = ("base_date_time", "geometry", "mmsi", "sog")
CAP = 16 * 2**20
SLICE = 256 * 2**10


def radar():
    params = [("collection_concept_id", "C1214470561-ASF"), ("page_size", 6)]
    params.extend(("producer_granule_id[]", stem) for stem in CASES.values())
    with requests.get(CMR, params=params, stream=True, timeout=10) as response:
        response.raise_for_status()
        content = response.raw.read(80_001, decode_content=True)
    assert len(content) <= 80_000
    source = json.loads(content)["feed"]["entry"]
    data = {}
    for entry in source:
        full = entry["producer_granule_id"]
        key = full[-4:]
        assert CASES[key] == full
        coords = list(map(float, entry["polygons"][0][0].split()))
        footprint = Polygon(list(zip(coords[1::2], coords[::2])))
        times = tuple(datetime.fromisoformat(entry[field][:-1]) for field in ("time_start", "time_end"))
        assert footprint.is_valid
        expected_link = "https://datapool.asf.alaska.edu/RAW/SA/" + full + ".zip"
        assert any(link["href"] == expected_link for link in entry["links"])
        scans = []
        for link in (expected_link, expected_link.replace("datapool", "sentinel1")):
            with requests.get(link, headers={"Range": "bytes=0-7", "Accept-Encoding": "identity"},
                              stream=True, allow_redirects=False, timeout=10) as response:
                location = response.headers.get("Location", "").split("?", 1)[0]
                scans.append(dict(url=link, status=response.status_code, destination=location))
        data[key] = (entry["id"], full, footprint, times, scans)
    assert set(data) == set(CASES)
    return data


def official_session():
    session = requests.Session()
    session.trust_env = False
    return session


def verified_range(session, start, stop, size, etag):
    expected_length = stop - start
    with session.get(NOAA, headers={"Range": f"bytes={start}-{stop-1}", "If-Match": etag,
                                   "Accept-Encoding": "identity"}, stream=True,
                     allow_redirects=False, timeout=(5, 8)) as response:
        if (response.status_code != 206 or response.headers.get("ETag") != etag
                or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{size}"
                or int(response.headers.get("Content-Length", 0)) != expected_length
                or response.headers.get("Content-Encoding", "identity") != "identity"):
            raise ValueError(f"unverified range response {response.status_code}")
        body = response.raw.read(expected_length + 1)
    if len(body) != expected_length:
        raise ValueError("truncated verified range")
    return body


def footer():
    with official_session() as session:
        with session.head(NOAA, allow_redirects=False, timeout=(5, 8)) as response:
            response.raise_for_status()
            size, etag = int(response.headers["Content-Length"]), response.headers["ETag"]
        suffix = verified_range(session, size - 8, size, size, etag)
        num, = struct.unpack("<I", suffix[:4])
        assert suffix[-4:] == b"PAR1" and 0 < num <= 100_000
        schema = verified_range(session, size - 8 - num, size - 8, size, etag)
    return pq.read_metadata(io.BytesIO(b"PAR1" + schema + suffix)), size, etag, num


class SparseFile(io.RawIOBase):
    def __init__(self, ranges, size):
        self.ranges = sorted(ranges.items())
        self.starts = [position for position, _ in self.ranges]
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        if self.position < 0:
            raise OSError("negative seek")
        return self.position

    def readinto(self, target):
        wanted = min(len(target), self.size - self.position)
        copied = 0
        while copied < wanted:
            current = self.position + copied
            location = bisect_right(self.starts, current) - 1
            if location < 0:
                raise OSError("missing authorized span")
            begin, content = self.ranges[location]
            source = current - begin
            if not 0 <= source < len(content):
                raise OSError("missing authorized span")
            step = min(wanted - copied, len(content) - source)
            target[copied:copied + step] = content[source:source + step]
            copied += step
        self.position += copied
        return copied


def projected(metadata, size, etag, footer_length):
    group = metadata.row_group(GROUP)
    chunks = {}
    part_counts = {}
    for name in COLUMNS:
        col = group.column(metadata.schema.names.index(name))
        begin = col.data_page_offset
        if col.has_dictionary_page:
            begin = min(begin, col.dictionary_page_offset)
        end = begin + col.total_compressed_size
        assert 4 <= begin < end <= size - footer_length - 8
        chunks[name] = (begin, end)
        part_counts[name] = end - begin
    assert sum(part_counts.values()) + footer_length + 8 <= CAP
    ordered = sorted(chunks.values())
    assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))
    tasks = [(i, min(i + SLICE, end)) for begin, end in ordered for i in range(begin, end, SLICE)]
    cutoff = time.monotonic() + 225

    def download(task):
        a, b = task
        failure = 'deadline'
        for delay in (0, 0.25, 0.75):
            if time.monotonic() >= cutoff:
                break
            time.sleep(delay)
            try:
                with official_session() as session:
                    return a, verified_range(session, a, b, size, etag)
            except (requests.RequestException, OSError, ValueError) as error:
                failure = type(error).__name__
        raise TimeoutError(f"incomplete projected part: {failure}")

    intervals = {}
    with ThreadPoolExecutor(12) as pool:
        jobs = [pool.submit(download, task) for task in tasks]
        for job in as_completed(jobs):
            a, data = job.result()
            intervals[a] = data
            if len(intervals) % 12 == 0:
                print(f"Verified {len(intervals)}/{len(tasks)} NOAA projection parts", flush=True)
    verify = sha256()
    for start, data in sorted(intervals.items()):
        verify.update(struct.pack("<QI", start, len(data)))
        verify.update(data)
    table = pq.ParquetFile(SparseFile(intervals, size), metadata=metadata,
                           pre_buffer=False, page_checksum_verification=True).read_row_group(GROUP, columns=COLUMNS)
    assert table.num_rows == group.num_rows
    return table, part_counts, verify.hexdigest(), len(intervals)


def eligible_groups(metadata, times):
    begin, end = times
    midpoint = begin + (end - begin) / 2
    low, high = midpoint - timedelta(seconds=180), midpoint + timedelta(seconds=180)
    groups = []
    for i in range(metadata.num_row_groups):
        c = metadata.row_group(i).column(metadata.schema.names.index("base_date_time"))
        stats = c.statistics
        if stats is None or not stats.has_min_max or (stats.min <= high and stats.max >= low):
            groups.append(i)
    return groups


def aggregate(table, footprint, times):
    begin, end = (np.datetime64(x, "ms") for x in times)
    midpoint = begin + (end - begin) // 2
    actual_time = table["base_date_time"].to_numpy()
    candidate = np.flatnonzero(np.abs(actual_time - midpoint) <= np.timedelta64(180, "s"))
    data = table.take(candidate)
    local_time = actual_time[candidate]
    dates = np.abs(local_time - midpoint)
    points = shapely.from_wkb(data["geometry"].to_pylist(), on_invalid="ignore")
    valid = shapely.is_valid(points) & np.isfinite(shapely.get_x(points)) & np.isfinite(shapely.get_y(points))
    in_footprint = valid & shapely.covers(footprint, points)
    ids = data["mmsi"].to_numpy()
    sog = data["sog"].to_numpy()
    id_valid = np.isfinite(ids) & (ids >= 100_000_000) & (ids <= 999_999_999)
    moving = np.isfinite(sog) & (sog >= 1) & (sog <= 50)
    counted = {}
    windows = {str(sec): dates <= np.timedelta64(sec, "s") for sec in (30, 60, 180)}
    windows["during_nominal"] = (local_time >= begin) & (local_time <= end)
    for key, window in windows.items():
        good = window & in_footprint
        counted[key] = dict(nationwide_points=int(window.sum()), invalid_geometry=int((window & ~valid).sum()),
                            nominal_footprint_points=int(good.sum()), unique_valid_mmsi=int(len(np.unique(ids[good & id_valid]))),
                            moving_mmsi_at_least_1kt=int(len(np.unique(ids[good & id_valid & moving]))))
    strict = windows["60"] & in_footprint & id_valid & moving
    before = set(ids[strict & (local_time <= midpoint)])
    after = set(ids[strict & (local_time >= midpoint)])
    return counted, len(before & after)


def run():
    acquisitions = radar()
    metadata, size, etag, footer_length = footer()
    print(f"NOAA official fixed object {etag}, retained groups " + str({key: eligible_groups(metadata, val[3]) for key, val in acquisitions.items()}), flush=True)
    points, projection, digest, requests = projected(metadata, size, etag, footer_length)
    receipt = dict(source=NOAA, object_bytes=size, etag=etag, archive_row_groups=metadata.num_row_groups,
                   archive_rows=metadata.num_rows, footer_bytes=footer_length + 8,
                   decoded_rows=points.num_rows, decoded_group=GROUP, accepted_projection_bytes=sum(projection.values()),
                   projection=projection, projected_range_responses=requests, projection_digest=digest,
                   ais_rows_or_locations_written=0, original_radar_bytes_read=0, full_detector_eligible=False, cases={})
    for key, (uid, product, footprint, times, transport) in acquisitions.items():
        windows, moving = aggregate(points, footprint, times)
        receipt["cases"][key] = dict(cmr_id=uid, product=product, times_utc=[x.isoformat() + "Z" for x in times],
                                     nominal_wsen=footprint.bounds, raw_access_trace=transport, windows=windows,
                                     required_groups=eligible_groups(metadata, times), moving_both_sides_within_60s=moving)
    return receipt


if __name__ == "__main__":
    start = time.monotonic()
    result = run()
    result["elapsed_seconds"] = round(time.monotonic() - start, 3)
    with Path(__file__).with_name("savannah_projected.json").open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)
