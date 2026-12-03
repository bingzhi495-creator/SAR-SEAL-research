"""Retrieve first and last measured RFInject packet headers with bounded HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from statistics import median
from urllib.parse import urlparse

import requests

HERE = Path(__file__).resolve().parent
BASE = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
ASSETS = {
    "20240403": "s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr",
    "20241026": "s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr",
}
GROUPS = {
    "20240403": (7, 10, 13, 16, 19, 22, 25, 28, 31, 34),
    "20241026": (1, 4, 7, 10, 13, 16, 19),
}
HEAD = 16 << 10
RANGE_HALF_WIDTHS = (16 << 10, 64 << 10, 128 << 10)
PACKET = re.compile(r'\{\s*"packet_version_number"')
META_PREFIX = re.compile(r'"metadata"\s*:\s*\[\s*')
META_CLOSE = re.compile(r'\s*\],\s*"rfi_params"\s*:')
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
GPS_MINUS_UTC_2024 = 18


def get(url, span=None, max_full_bytes=8192):
    headers = {"Accept-Encoding": "identity"}
    if span is not None:
        headers["Range"] = f"bytes={span[0]}-{span[1] - 1}"
    for _ in range(4):
        host = urlparse(url).hostname
        if host != "huggingface.co" and not (host and host.startswith("cas-bridge.")
                                             and host.endswith(".hf.co")):
            raise ValueError("Unexpected public host")
        with requests.get(url, headers=headers, auth=lambda r: r, allow_redirects=False,
                          stream=True, timeout=(7, 15)) as r:
            if r.is_redirect:
                url = r.headers["Location"]
                continue
            if span is None:
                if r.status_code != 200:
                    raise IOError(f"Expected public JSON, received HTTP {r.status_code}")
                cap = max_full_bytes
                total = None
            else:
                expected = f"bytes {span[0]}-{span[1] - 1}/"
                content_range = r.headers.get("Content-Range", "")
                if r.status_code != 206 or not content_range.startswith(expected):
                    raise IOError("The public server did not honor the requested exact byte range")
                cap = span[1] - span[0]
                total = int(content_range[len(expected):])
            payload = r.raw.read(cap + 1)
            if len(payload) > cap or (span is not None and len(payload) != cap):
                raise IOError("Truncated or over-budget metadata response")
            return payload, total
    raise IOError("Too many public download redirects")


def packet_windows(text):
    parser = json.JSONDecoder()
    for m in PACKET.finditer(text):
        try:
            packet, stop = parser.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        yield m.start(), stop, packet


def utc(packet):
    return GPS_EPOCH + timedelta(seconds=packet["coarse_time"] - GPS_MINUS_UTC_2024,
                                 microseconds=packet["fine_time"] * 1.e6)


def burst(day, index):
    url = f"{BASE}{ASSETS[day]}/burst_{index}/"
    echo_raw, _ = get(url + "echo/zarr.json")
    echo = json.loads(echo_raw)
    shape = echo["shape"]
    chunk = echo["chunk_grid"]["configuration"]["chunk_shape"]
    if len(shape) != 2 or shape[0] < 64 or echo["data_type"] != "complex64":
        raise ValueError("Unexpected public clean echo array layout")
    head, total = get(url + "zarr.json", (0, HEAD))
    prefix = head.decode("ascii")
    p = list(packet_windows(prefix))
    key = META_PREFIX.search(prefix)
    if len(p) < 4 or key is None or key.end() != p[0][0]:
        raise ValueError("Cannot validate the first HEADER row of public metadata")
    first = p[0][2]
    size = median(b[0] - a[0] for a, b in zip(p[:-1], p[1:], strict=True))
    estimate = int(p[0][0] + shape[0] * size)
    used = HEAD + len(echo_raw)
    ranges = [[0, HEAD]]
    last = None
    for width in RANGE_HALF_WIDTHS:
        lo, hi = max(HEAD, estimate - width), min(total, estimate + width)
        ranges.append([lo, hi])
        raw, exact_total = get(url + "zarr.json", (lo, hi))
        if exact_total != total:
            raise IOError("Public group metadata length changed within one read")
        used += len(raw)
        text = raw.decode("ascii")
        endings = [p for _, j, p in packet_windows(text) if META_CLOSE.match(text, pos=j)]
        if len(endings) > 1:
            raise ValueError("Ambiguous metadata packet array end")
        if endings:
            last = endings[0]
            break
    if last is None:
        raise IOError("Exact last measured packet was outside the limited metadata range search")
    a, b = utc(first), utc(last)
    span = (b - a).total_seconds()
    if (first["swath_number"] != 12 or last["swath_number"] != 12 or span <= 0
            or last["pri_count"] - first["pri_count"] != shape[0] - 1
            or abs(span - (shape[0] - 1) * first["pri"]) > .00005
            or first["samples_per_line"] != shape[1] or last["samples_per_line"] != shape[1]):
        raise ValueError("Packet group fails common acquisition, shape and clock checks")
    return {
        "index": index, "swath": "IW3", "packet_swath_number": first["swath_number"],
        "first_utc": a.isoformat(), "last_utc": b.isoformat(), "midpoint_utc": (a + (b - a) / 2).isoformat(),
        "end_basis": "last_measured_packet", "span_seconds": span, "pulse_count": shape[0],
        "pri_s": first["pri"], "first_last_pri_count": [first["pri_count"], last["pri_count"]],
        "echo_shape": shape, "echo_chunks": chunk, "echo_dtype": echo["data_type"],
        "whole_echo_uncompressed_bytes": 8 * shape[0] * shape[1],
        "public_metadata_read_bytes": used, "group_metadata_object_total_bytes": total,
        "group_metadata_ranges_start_inclusive_stop_exclusive": ranges,
    }


def publish(day, groups, destination):
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda group: burst(day, group), groups))
    document = {
        "date": day, "source": BASE + ASSETS[day], "groups": results,
        "gps_minus_utc_seconds": GPS_MINUS_UTC_2024,
        "metadata_total_received_bytes": sum(x["public_metadata_read_bytes"] for x in results),
        "raw_signal_bytes_read": 0, "ais_data_read": False, "formal_confirmation_scored": False,
    }
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", choices=GROUPS)
    parser.add_argument("--groups", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    requested = GROUPS[args.day] if args.groups is None else tuple(args.groups)
    if len(set(requested)) != len(requested) or not set(requested) <= set(GROUPS[args.day]):
        parser.error("Use distinct registered groups")
    target = args.output or HERE / f"timing_{args.day}_public_rfinject.json"
    publish(args.day, requested, target)
