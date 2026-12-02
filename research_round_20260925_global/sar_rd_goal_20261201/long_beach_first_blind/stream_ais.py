"""Read one full NOAA day by verified byte ranges without writing source data."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import md5, sha256
from time import sleep

import requests
import zstandard


URL = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-09.csv.zst"
SIZE = 172243021
BLOCK = 4 * 1024 * 1024
DAY = "2025-01-09"


def metadata():
    with requests.Session() as session:
        session.trust_env = False
        h = session.head(URL, timeout=(12, 35), allow_redirects=False)
        h.raise_for_status()
        assert h.status_code == 200 and int(h.headers["Content-Length"]) == SIZE
        return h.headers["ETag"], h.headers["Content-MD5"]


def chunk(start, etag):
    stop = min(start + BLOCK, SIZE) - 1
    headers = {"Range": f"bytes={start}-{stop}", "If-Match": etag,
               "x-ms-range-get-content-md5": "true", "Accept-Encoding": "identity"}
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(3):
            try:
                with session.get(URL, params={"source_bytes": f"{start}-{stop}"},
                                 headers=headers, stream=True, allow_redirects=False, timeout=(12, 45)) as r:
                    r.raise_for_status()
                    assert r.status_code == 206 and r.headers["Content-Range"] == f"bytes {start}-{stop}/{SIZE}"
                    assert r.headers["ETag"] == etag
                    data = r.raw.read(stop - start + 2)
                    assert len(data) == stop - start + 1
                    if "Content-MD5" in r.headers:
                        assert b64encode(md5(data).digest()).decode() == r.headers["Content-MD5"]
                    return data
            except requests.RequestException:
                if attempt == 2:
                    raise
                sleep(attempt + 1)


def read(midpoint, bounds):
    digest = sha256()
    azure_digest = md5()
    etag, md5_expected = metadata()
    frame = zstandard.ZstdDecompressor().decompressobj()
    west, south, east, north = bounds
    lower, upper = (datetime.fromtimestamp(midpoint + delta, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    for delta in (-180, 180))
    buffer = b""
    header = params = None
    records = []
    rows = in_time = decompressed = transferred = 0
    first, last = "9999", ""
    ranges = list(range(0, SIZE, BLOCK))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(ranges), 4):
            payloads = pool.map(lambda offset: chunk(offset, etag), ranges[i:i + 4])
            for data in payloads:
                if params is None:
                    params = zstandard.get_frame_parameters(data)
                digest.update(data)
                azure_digest.update(data)
                transferred += len(data)
                decoded = frame.decompress(data)
                decompressed += len(decoded)
                lines = (buffer + decoded).split(b"\n")
                buffer = lines.pop()
                reader = csv.reader((line.decode("utf-8-sig") for line in lines))
                if header is None:
                    header = next(reader)
                    key, time, lon, lat, vessel = [header.index(k) for k in
                                                  ("mmsi", "base_date_time", "longitude", "latitude", "vessel_type")]
                for row in reader:
                    assert len(row) == len(header)
                    rows += 1
                    t = row[time]
                    first, last = min(first, t), max(last, t)
                    if not lower <= t <= upper:
                        continue
                    in_time += 1
                    x, y = float(row[lon]), float(row[lat])
                    if west - .025 <= x <= east + .025 and south - .025 <= y <= north + .025:
                        seconds = datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp()
                        records.append((row[key], seconds, x, y, int(row[vessel] or 0)))
            print(f"Verified compressed bytes {transferred}/{SIZE}", flush=True)
    assert frame.eof and not frame.unused_data and not buffer.strip()
    assert transferred == SIZE and decompressed == params.content_size
    assert b64encode(azure_digest.digest()).decode() == md5_expected
    assert first.startswith(DAY) and last.startswith(DAY)
    return records, dict(source=URL, bytes=transferred, ranges=len(ranges), etag=etag,
                         verified_whole_md5=md5_expected, compressed_sha256=digest.hexdigest(),
                         uncompressed_bytes=decompressed, completed_zstandard_frame=frame.eof,
                         frame_has_checksum=params.has_checksum, first_report_utc=first, last_report_utc=last,
                         complete_rows=rows, time_rows_nationwide=in_time,
                         padded_footprint_rows=len(records), formal_confirmation_scored=False)
