"""Read the verified NOAA daily point file only in the projected published ranges."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
from threading import local
import time
import sys

import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "charleston_all_ais_aug11"
sys.path.insert(0, str(PRIOR))
from geoparquet_footer import footer

DAY = "2024-08-11"
STEM = "CAPELLA_C09_SS_CPHD_HH_20240811231944_20240811231958"
SIZE = 316_636_164
ETAG = "0x8DDB01C58C727DB"
MAX_BYTES = 35_601_526
GROUPS = (8, 9)
COLUMNS = ("base_date_time", "geometry", "mmsi", "vessel_type", "sog")
SPAN = 131_072
WORKERS = 12
DEADLINE = 420
LOCAL = local()


@dataclass(frozen=True)
class Part:
    group: int
    col: str
    start: int
    stop: int

    @property
    def length(self):
        return self.stop - self.start


def verify_metadata():
    prior = json.loads((PRIOR / "geoparquet_footer.json").read_bytes())["daily_paths"]
    day = next(d for d in prior if d["day"] == DAY)
    index = json.loads((PRIOR / "geoparquet_page_probe.json").read_bytes())["daily_paths"]
    saved = next(d for d in index if d["day"] == DAY)
    planned = next(case for case in day["cases"] if "23:19:" in case["acquisition_utc_center"])
    if (day["object_bytes"], day["etag"], planned["projected_total_bytes"], tuple(planned["retained_row_groups"])) != (SIZE, ETAG, MAX_BYTES, GROUPS):
        raise ValueError("Prior footer identity or 23:19 projection changed")
    for route in (False, True, False):
        try:
            with requests.Session() as session:
                session.trust_env = route
                metadata, size, etag, n = footer(session, day["url"])
            break
        except (requests.RequestException, HTTPError, TimeoutError):
            continue
    else:
        raise TimeoutError("Live official projected footer unreachable")
    if (size, etag, n) != (SIZE, ETAG, day["footer_bytes"]):
        raise ValueError("Live footer and locked source identity differ")
    if (metadata.num_rows, metadata.num_row_groups) != (day["rows"], day["groups"]):
        raise ValueError("Live shape and locked source identity differ")
    projected = []
    from datetime import datetime, timedelta
    center = datetime.fromisoformat(planned["acquisition_utc_center"][:26])
    tcol = metadata.schema.names.index("base_date_time")
    left, right = center - timedelta(seconds=180), center + timedelta(seconds=180)
    available = []
    for group_id in range(metadata.num_row_groups):
        stat = metadata.row_group(group_id).column(tcol).statistics
        if stat is None or not stat.has_min_max or (stat.min <= right and left <= stat.max):
            available.append(group_id)
    if tuple(available) != GROUPS:
        raise ValueError("Current time range intersects different row groups")
    for group_id in GROUPS:
        group = metadata.row_group(group_id)
        for col in COLUMNS:
            part = group.column(metadata.schema.names.index(col))
            offsets = [part.data_page_offset]
            if part.has_dictionary_page:
                offsets.append(part.dictionary_page_offset)
            item = Part(group_id, col, min(offsets), min(offsets) + part.total_compressed_size)
            ref = saved["groups"][str(group_id)]["columns"][col]
            if (item.start, item.stop, part.compression) != (ref["start"], ref["end_inclusive"]+1, ref["compression"]):
                raise ValueError("Live column chunk extent and locked offset differ")
            projected.append(item)
    projected.sort(key=lambda p:p.start)
    if sum(p.length for p in projected) != MAX_BYTES or any(a.stop > b.start for a,b in zip(projected,projected[1:])):
        raise ValueError("Projected data ranges overlap or exceed original budget")
    return day["url"], metadata, projected


def get_exact(url, part, cutoff):
    data = bytearray()
    errors = Counter()
    requests_count = 0
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.trust_env = False
    session = LOCAL.session
    for _ in range(3):
        if len(data) == part.length or time.monotonic() >= cutoff:
            break
        first, last = part.start + len(data), part.stop - 1
        requests_count += 1
        try:
            with session.get(url, headers={
                "Range":f"bytes={first}-{last}", "If-Match":ETAG, "Accept-Encoding":"identity"},
                stream=True, allow_redirects=False, timeout=(4,7)) as response:
                if (response.status_code != 206 or response.headers.get("ETag") != ETAG
                        or response.headers.get("Content-Range") != f"bytes {first}-{last}/{SIZE}"
                        or int(response.headers.get("Content-Length",0)) != last-first+1
                        or response.headers.get("Content-Encoding","identity") != "identity"):
                    errors[f"unverified_http_{response.status_code}"] += 1
                    continue
                for span in response.iter_content(8192):
                    if len(data) + len(span) > part.length:
                        raise ValueError("Verified range exceeds projected length")
                    data.extend(span)
                    if time.monotonic() >= cutoff:
                        break
        except (requests.RequestException, HTTPError, TimeoutError) as exc:
            errors[type(exc).__name__] += 1
    return part, data, requests_count, errors


class SparseFile(io.RawIOBase):
    """A seekable in-memory view of verified projected intervals only."""

    def __init__(self, spans, size):
        self.spans = sorted(spans)
        self.starts = [x[0] for x in self.spans]
        self.length = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.length
        elif whence != io.SEEK_SET:
            raise ValueError("invalid seek basis")
        if offset < 0:
            raise ValueError("negative seek")
        self.position = offset
        return offset

    def readinto(self, target):
        end = min(self.position+len(target), self.length)
        pos = self.position
        while pos < end:
            index = bisect_right(self.starts, pos)-1
            if index < 0:
                raise OSError("No verified bytes at projected read offset")
            start, value = self.spans[index]
            if pos >= start+len(value):
                raise OSError("Requested gap outside verified projection")
            step = min(end-pos, start+len(value)-pos)
            target[pos-self.position:pos-self.position+step] = value[pos-start:pos-start+step]
            pos += step
        read = end-self.position
        self.position = end
        return read


def transport(url, projected, details, limit=DEADLINE):
    cutoff = time.monotonic()+limit
    priority = {col:index for index,col in enumerate(COLUMNS)}
    chunks = [Part(p.group,p.col,s,min(p.stop,s+SPAN))
              for p in sorted(projected,key=lambda p:(priority[p.col],p.group))
              for s in range(p.start,p.stop,SPAN)]
    received = Counter()
    errors = Counter()
    buffers = {}
    last_notice = 0
    t0 = time.monotonic()
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(get_exact,url,p,cutoff) for p in chunks]
        for f in as_completed(jobs):
            part, data, n, why = f.result()
            received[(part.group,part.col)] += len(data)
            errors.update(why)
            details["requests"] += n
            if len(data) == part.length:
                buffers[part.start] = data
            if sum(received.values()) >= last_notice+1_048_576:
                last_notice = sum(received.values())
                print(f"Accepted {last_notice} authentic projected bytes",flush=True)
    details["elapsed_seconds"] = round(time.monotonic()-t0,3)
    details["accepted_bytes"] = sum(received.values())
    details["range_errors"] = dict(errors)
    details["parts"] = [
        dict(group=p.group,column=p.col,expected_bytes=p.length,accepted_bytes=received[(p.group,p.col)],
             complete=received[(p.group,p.col)]==p.length)
        for p in projected
    ]
    details["complete"] = details["accepted_bytes"] == MAX_BYTES
    verified = [p for p in projected if received[(p.group,p.col)]==p.length]
    # Keep complete columns only. Projection chunks have no gaps inside one column.
    spans = [(s,buffers[s]) for p in verified for s in range(p.start,p.stop,SPAN)]
    return verified, spans


def run():
    total_start = time.monotonic()
    receipt = dict(day=DAY, acquisition=STEM, etag=ETAG, transport=dict(requests=0),
                   formal_confirmation_scored=False, original_ais_rows_written=0, radar_signal_bytes_read=0)
    try:
        url, metadata, expected = verify_metadata()
        print(f"Verified 23:19 row groups and all {MAX_BYTES} projected bytes",flush=True)
        receipt["url"] = url
        verified, spans = transport(url,expected,receipt["transport"])
        if not verified:
            raise TimeoutError("No projected column completed")
        import score_projection
        receipt.update(score_projection.score(pq.ParquetFile(
            SparseFile([(0,b"PAR1"),*spans],SIZE), metadata=metadata, pre_buffer=False,
            page_checksum_verification=True), verified))
    except (ValueError, OSError, requests.RequestException, ImportError) as exc:
        reason = str(exc)[:150] if isinstance(exc,(TimeoutError,ImportError)) else ""
        receipt["terminal"] = dict(type=type(exc).__name__,reason=reason)
    receipt["total_elapsed_seconds"] = round(time.monotonic()-total_start,3)
    return receipt


if __name__ == "__main__":
    result = run()
    with (HERE/"projected_result.json").open("x",encoding="utf-8",newline="\n") as output:
        output.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False),flush=True)
    sys.exit("terminal" in result)
