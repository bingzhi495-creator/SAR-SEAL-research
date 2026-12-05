"""Pilot recovery of official, single-member ZIP CSV rows from bounded byte slices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import time
import zlib

import numpy as np
import requests


URL = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-04-03.zip"
ETAG = '"95863f59fc034c75194b5d12e348508e-66"'
LENGTH = 549_963_316
STAMP = re.compile(rb"^(03/04/2024 \d\d:\d\d:\d\d),")
CLOCK = re.compile(rb"(?:\r?\n)([^,\r\n]*[ \x00][0-2\x00][0-9\x00]:[0-5\x00][0-9\x00]:[0-5\x00][0-9\x00]),")


def read_range(start, length):
    result = bytearray()
    end = start + length - 1
    for attempt in range(4):
        current = start + len(result)
        if current > end:
            break
        with requests.Session() as client:
            client.trust_env = False
            url = f"{URL}?slice_pilot={current}-{end}"
            try:
                with client.get(url, headers={"Range": f"bytes={current}-{end}", "If-Match": ETAG},
                                stream=True, timeout=(7, 18), allow_redirects=False) as response:
                    actual = response.headers.get("Content-Range")
                    expected = f"bytes {current}-{end}/{LENGTH}"
                    if (response.status_code != 206 or actual != expected
                            or response.headers.get("ETag") != ETAG):
                        raise ValueError(f"unexpected public range at {current}: {response.status_code}, {actual}")
                    for chunk in response.iter_content(chunk_size=8192):
                        result.extend(chunk)
            except requests.RequestException:
                if attempt == 3:
                    raise
    if len(result) != length:
        raise ValueError(f"range at {start} yielded only {len(result)} bytes")
    return bytes(result)


def align(raw, shift):
    if shift == 0:
        return raw
    array = np.frombuffer(raw, dtype=np.uint8)
    return ((array[:-1] >> shift) | (array[1:] << (8 - shift))).tobytes()


def independent_start(raw, choice_limit=12):
    """Recover candidate starts when a sustained CSV structure confirms the decode."""
    winner = []
    dictionary = b"\0" * 32768
    for shift in range(8):
        aligned = align(raw, shift)
        prefix = np.frombuffer(aligned[:65_536], dtype=np.uint8)
        candidate_headers = np.flatnonzero(((prefix & 7) == 4) | ((prefix & 7) == 2))
        for at in candidate_headers:
            try:
                probe = zlib.decompressobj(-15, zdict=dictionary)
                decoded = probe.decompress(aligned[at:at+512])
                if len(decoded) < 80:
                    continue
                decoded += probe.decompress(aligned[at+512:at+8192], max_length=100_000)
                rows = decoded.split(b"\n")[1:-1]
                if len(rows) < 48 or sum(22 <= line.count(b",") <= 26 for line in rows) < .8 * len(rows):
                    continue
                readout = decode_at(raw, (int(at), shift), 0)
                winner.append(((int(at), shift), readout))
                if len(winner) >= choice_limit:
                    return winner
            except zlib.error:
                continue
    return winner


def decode_at(raw, start, marker):
    at, shift = start
    stream = zlib.decompressobj(-15, zdict=bytes([marker]) * 32768)
    return stream.decompress(align(raw[at:], shift))


def census_sample(readout):
    # Drop observations on either open byte-slice boundary.
    rows = readout.split(b"\n")[1:-1]
    complete = [row for row in rows if STAMP.match(row) and b"\0" not in row]
    clocks = [row[11:19].decode("ascii") for row in complete]
    rough_clocks = CLOCK.findall(readout)
    tail = [v[-8:].decode("ascii").replace("\0", "?") for v in rough_clocks]
    return {
        "bytes_decoded":len(readout), "lines":len(rows), "full_date_without_unknown_rows":len(clocks),
        "approximate_clock_count":len(rough_clocks), "remaining_unknown_bytes":readout.count(0),
        "first_complete_clock":clocks[0] if clocks else None,
        "last_complete_clock":clocks[-1] if clocks else None,
        "first_approximate_clock":tail[0] if tail else None,
        "last_approximate_clock":tail[-1] if tail else None,
        "complete_clocks_monotonic":all(a<=b for a,b in zip(clocks, clocks[1:])),
    }


def inspect(start, length):
    raw = read_range(start, length)
    block_starts = independent_start(raw)
    return dict(start=start, byte_count=length, raw_sha256=sha256(raw).hexdigest(),
                candidates=[dict(offset=loc, **census_sample(out)) for loc,out in block_starts]), raw, block_starts


def byte_zero_control():
    raw = read_range(0, 131_072)
    if raw[:4] != b"PK\x03\x04" or struct.unpack_from("<H", raw, 8)[0] != 8:
        raise ValueError("Official ZIP byte-zero control is not a DEFLATE local member")
    at = 30 + sum(struct.unpack_from("<HH", raw, 26))
    out = zlib.decompressobj(-15).decompress(raw[at:])
    return dict(compressed_bytes=len(raw), data_start=at, byte_sha256=sha256(raw).hexdigest(),
                **census_sample(out))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("starts",type=int,nargs="+")
    cli.add_argument("--length",type=int,default=262_144)
    cli.add_argument("--byte-zero-control",action="store_true")
    args=cli.parse_args()
    clock=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        probes=list(pool.map(lambda start: inspect(start,args.length)[0],args.starts))
    result=dict(url=URL,etag=ETAG,probes=probes,
                byte_zero_control=byte_zero_control() if args.byte_zero_control else None,
                elapsed_seconds=round(time.monotonic()-clock,2),exact_reference_scored=False,
                positions_written=False)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
