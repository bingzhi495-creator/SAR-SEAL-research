"""Recompute anonymous Long Beach admission counts from one CRC-checked ZIP member."""
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import zlib

import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "unscored_short_cphd_reference"))
from admit import PUBLIC, official_support
from noaa_feb02_aggregate import screen

DAY = "2025-02-02"
FIRST = 414019904
PACKED_SIZE = 1515957
ARCHIVE_SIZE = 490136859
UNPACKED_SIZE = 1964740
MEMBER_CRC = 0x7B70608F
ASSET = "national_port_ais_2025.zip"
ROUTES = (
    (f"https://zenodo.org/records/22169952/files/{ASSET}", {"download": 1}),
    (f"https://zenodo.org/api/records/23943768/files/{ASSET}/content", None),
    (f"https://zenodo.org/records/23943768/files/{ASSET}", None),
)


def read_member():
    """Accept an exact response only, resuming within the one-member cap if needed."""
    received = bytearray()
    notes = []
    deadline = time.monotonic() + 125
    for url, parameters in ROUTES:
        if len(received) == PACKED_SIZE or time.monotonic() >= deadline:
            break
        before = len(received)
        span = f"{FIRST + before}-{FIRST + PACKED_SIZE - 1}"
        expected = PACKED_SIZE - before
        request_headers = {"Range": f"bytes={span}", "Accept-Encoding": "identity"}
        status = None
        begin = time.monotonic()
        try:
            with requests.Session() as session:
                session.trust_env = False
                with session.get(url, params=parameters or {"range_key": span}, headers=request_headers,
                                 timeout=(5, 16), stream=True, allow_redirects=False) as response:
                    status = response.status_code
                    content_length = response.headers.get("Content-Length")
                    if (status != 206 or response.headers.get("Content-Range") != f"bytes {span}/{ARCHIVE_SIZE}"
                            or (content_length and int(content_length) != expected)):
                        raise ValueError("Unexpected response to exact public ZIP range")
                    for chunk in response.iter_content(4096):
                        if len(received) + len(chunk) > PACKED_SIZE:
                            raise ValueError("Response exceeds verified member size")
                        received.extend(chunk)
                        if time.monotonic() >= deadline:
                            raise TimeoutError("ZIP member wall deadline")
            terminal = "complete" if len(received) == PACKED_SIZE else "short"
        except (requests.RequestException, HTTPError, TimeoutError, ValueError) as exc:
            terminal = type(exc).__name__
        notes.append(dict(route=url, status=status, interval=span, bytes=len(received) - before,
                          terminal=terminal, seconds=round(time.monotonic() - begin, 2)))
    if len(received) != PACKED_SIZE:
        return None, notes
    decoded = zlib.decompress(received, -15)
    if len(decoded) != UNPACKED_SIZE or zlib.crc32(decoded) != MEMBER_CRC:
        raise ValueError("CRC or uncompressed size of the public member changed")
    return decoded, notes


def main():
    member, notes = read_member()
    if member is None:
        print(json.dumps(dict(transfer=notes, reference_complete=False), indent=2))
        return
    parquet = pq.ParquetFile(BytesIO(member))
    columns = ["mmsi", "timestamp", "lat", "lon", "sog", "vessel_type", "source_file"]
    rows = parquet.read(columns=columns).to_pandas()
    if len(rows) != 154929 or set(rows.source_file) != {f"ais-{DAY}.csv.zst"}:
        raise ValueError("Published member row count or day tag changed")
    candidates = json.loads((PUBLIC / "newark_march19_bounded_rd/intake.json").read_bytes())["items"]
    source = next(x for x in candidates if x["date"] == DAY)
    screened = json.loads((PUBLIC / "us_port_cphd_reference_screen/intake.json").read_bytes())["cases_2025"]
    nominal = next(x["utc_start_center_stop"] for x in screened if x["utc_start_center_stop"][0].startswith(DAY))
    radar, footprint, common, wgs = official_support(source)
    result = screen(rows, footprint, common, wgs, radar["pvp_clock"], nominal)
    print(json.dumps(dict(transfer=notes, reference_complete=True, member_crc32=f"{MEMBER_CRC:08x}",
                          member_rows=len(rows), waveform_read_bytes=0,
                          reference_positions_retained=False, aggregate=result), indent=2))


if __name__ == "__main__":
    main()
