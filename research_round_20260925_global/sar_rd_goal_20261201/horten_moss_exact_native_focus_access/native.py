"""Read small, exact ranges from the MET Norway public Sentinel-1 SAFE ZIPs."""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from io import RawIOBase
from itertools import accumulate
import json
from pathlib import Path
import re
import runpy
from struct import unpack_from
from time import sleep
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests

HERE = Path(__file__).resolve().parent
SPAN_SOURCE = HERE.parent / "s1_l0_packet_span" / "packet_span.py"
SPAN = runpy.run_path(str(SPAN_SOURCE))
ROOT = "https://nbstds.met.no/thredds/"
PRODUCTS = {
    "A8BD": ("S1C/2026/12/05/IW", "S1C_IW_RAW__0SDV_20261205T170125_20261205T170157_010642_015480_A8BD",
             "2026-12-05T17:01:45.372392Z", "2026-12-05T17:01:48.488615Z", 12, "092712"),
    "379E": ("S1D/2026/12/06/IW", "S1D_IW_RAW__0SDV_20261206T165319_20261206T165351_005787_00B231_379E",
             "2026-12-06T16:53:46.466957Z", "2026-12-06T16:53:49.552347Z", 10, "311802"),
    "0C85": ("S1D/2026/12/06/IW", "S1D_IW_RAW__0SDV_20261206T165344_20261206T165416_005787_00B231_0C85",
             "2026-12-06T16:53:46.466957Z", "2026-12-06T16:53:49.552347Z", 10, "311802"),
}
ISP_SYNC = bytes.fromhex("352ef853")


class Archive(RawIOBase):
    def __init__(self, url, cap=3_500_000):
        super().__init__()
        self.url, self.cap = url, cap
        self.known_bytes = None
        self.position = 0
        self.transferred = 0
        self.reads = []
        if self.get(0, 4) != b"PK\x03\x04":
            raise ValueError("Missing exact ZIP signature")

    def get(self, first, count):
        if first < 0 or count <= 0 or self.transferred + count > self.cap:
            raise ValueError("Invalid or unbudgeted byte range")
        last = first + count - 1
        for attempt in range(3):
            try:
                with requests.get(self.url, timeout=(8, 25), stream=True, auth=lambda q: q,
                                  headers={"Accept-Encoding": "identity", "Range": f"bytes={first}-{last}"}) as reply:
                    span = reply.headers.get("Content-Range")
                    match = re.fullmatch(rf"bytes {first}-{last}/(\d+)", span or "")
                    if reply.status_code in (502, 503, 504) and attempt < 2:
                        sleep(attempt + 1)
                        continue
                    if reply.status_code != 206 or match is None:
                        raise RuntimeError(f"Public archive returned HTTP {reply.status_code} for {first}-{last}")
                    body = reply.raw.read(count + 1)
                    total = int(match[1])
                    if len(body) != count or self.known_bytes not in (None, total):
                        raise ValueError("Archive response changed size or exact range")
                    self.known_bytes = total
                    self.transferred += len(body)
                    self.reads.append({"content_range": span, "bytes": len(body), "sha256": sha256(body).hexdigest()})
                    return body
            except requests.RequestException:
                if attempt == 2:
                    raise
                sleep(attempt + 1)
        raise RuntimeError("No valid public range response")

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.known_bytes)[whence] + offset
        if not 0 <= self.position <= self.known_bytes:
            raise OSError("Seek out of bounds")
        return self.position

    def read(self, count=-1):
        left = self.known_bytes - self.position
        count = left if count < 0 else min(left, count)
        payload = self.get(self.position, count) if count else b""
        self.position += len(payload)
        return payload


def member_start(archive, entry):
    header = archive.get(entry.header_offset, 30)
    name_size, extra_size = unpack_from("<HH", header, 26)
    if header[:4] != b"PK\x03\x04" or entry.compress_type != 0:
        raise ValueError("Expected byte-addressable stored local ZIP member")
    if archive.get(entry.header_offset + 30, name_size).decode() != entry.filename:
        raise ValueError("Local and central names differ")
    return entry.header_offset + 30 + name_size + extra_size


def measure(suffix, pol, max_packets=32, shift_ms=0, return_payload=False, match_swath=True):
    path, product, nominal_start, nominal_stop, swath, burst = PRODUCTS[suffix]
    begin, end = SPAN["utc"](nominal_start), SPAN["utc"](nominal_stop)
    centre = begin + (end - begin) / 2 + timedelta(milliseconds=shift_ms)
    if not begin < centre < end:
        raise ValueError("Offset leaves the bound official burst interval")
    url = f"{ROOT}fileServer/nbsArchive/{path}/{product}.zip"
    archive = Archive(url)
    with ZipFile(archive) as source:
        infos = source.infolist()
        named = {x.filename.rsplit("/", 1)[-1]: x for x in infos}
        scientific, = [x for n, x in named.items() if f"-s-{pol}-" in n and n.endswith(".dat")
                       and not n.endswith(("-index.dat", "-annot.dat"))]
        stem = scientific.filename.rsplit("/", 1)[-1][:-4]
        annotation = source.read(named[stem + "-annot.dat"])
        index = source.read(named[stem + "-index.dat"])
        manifest = source.read(named["manifest.safe"])
    offset = member_start(archive, scientific)
    tree = ET.fromstring(manifest)
    clock = {field: [node.text for node in tree.findall(f".//{{*}}{field}")] for field in ("startTime", "stopTime")}
    plan = SPAN["plan_span"](index, annotation, scientific.file_size, begin, end)
    times, sizes, missing = SPAN["read_annotations"](annotation)
    cumulative = list(accumulate(sizes, initial=0))
    now = SPAN["microseconds"](centre - SPAN["EPOCH_ANNOTATION"])
    swath_checks = []
    if match_swath:
        start_clock = SPAN["microseconds"](begin - SPAN["EPOCH_ANNOTATION"])
        end_clock = SPAN["microseconds"](end - SPAN["EPOCH_ANNOTATION"])
        fixed_probes = [start_clock + int((end_clock - start_clock) * fraction)
                        for fraction in (.12, .25, .38, .63, .75, .88)]
        probe_times = [now] + sorted(fixed_probes, key=lambda candidate: abs(candidate - now))
        for candidate in probe_times:
            packet_id = bisect_left(times, candidate)
            header = archive.get(offset + cumulative[packet_id], 68)
            if header[12:16] != ISP_SYNC:
                raise ValueError("Fixed timing probe is not a valid packet header")
            swath_checks.append({"utc": (SPAN["EPOCH_ANNOTATION"] + timedelta(microseconds=times[packet_id])).isoformat(),
                                 "swath": header[64], "signal_type": header[63] >> 4})
            if header[64] == swath and header[63] >> 4 == 0:
                now = candidate
                break
        else:
            raise ValueError(f"Fixed probes did not find expected swath: {swath_checks}")
    skip = bisect_left(times, now) - max_packets // 2
    stop = skip + max_packets
    if not plan["first_packet_zero_based"] <= skip < stop - 1 <= plan["last_packet_zero_based"]:
        raise ValueError("Requested sample exceeds matched burst time")
    first = cumulative[skip]
    count = cumulative[stop] - first
    raw = archive.get(offset + first, count)
    channels = Counter()
    sample_index = []
    for i in range(skip, stop):
        relative = cumulative[i] - first
        packet = raw[relative:relative + sizes[i]]
        match_size = len(packet) == 7 + int.from_bytes(packet[4:6], "big")
        if not match_size or packet[12:16] != ISP_SYNC:
            raise ValueError("Native CCSDS lengths/sync differ from original annotation")
        packet_id = int.from_bytes(packet[29:33], "big")
        pri = int.from_bytes(packet[33:37], "big")
        packet_swath = packet[64]
        signal = packet[63] >> 4
        channels[str((packet_swath, signal))] += 1
        sample_index.append({"relative_byte_offset": relative, "packet_bytes": len(packet), "swath": packet_swath,
                             "signal_type": signal, "PRI_counter": pri, "space_packet_counter": packet_id,
                             "baq_mode": packet[37] & 31, "range_decimation": packet[40],
                             "quadratures": int.from_bytes(packet[65:67], "big"),
                             "error_flag": packet[37] >> 7, "rx_channel": packet[21] & 15,
                             "missing_frames": missing[i]})
    era = SPAN["EPOCH_ANNOTATION"]
    summary = {"product": product, "polarization": pol, "url": url, "focused_burst": burst,
            "manifest_clocks": clock, "archive_length": archive.known_bytes, "archive_members": len(infos),
            "native_member": scientific.filename, "native_member_archive_offset": offset,
            "native_member_size": scientific.file_size, "native_member_compression": scientific.compress_type,
            "annotation_and_index_validated_utc_span": plan,
            "expected_echo_swath": swath, "science_utc_bound": [(era + timedelta(microseconds=times[i])).isoformat() for i in (skip, stop - 1)],
            "science_member_range": [first, first + count - 1], "science_outer_range": [offset + first, offset + first + count - 1],
            "science_bytes": len(raw), "science_sha256": sha256(raw).hexdigest(), "swath_signal_counts": dict(channels),
            "all_packets_match_expected_echo_swath": channels == {(str((swath, 0))): max_packets},
            "fixed_header_probes": swath_checks, "packet_index": sample_index,
            "network_bytes": archive.transferred, "http_receipts": archive.reads}
    return (summary, raw) if return_payload else summary


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=HERE / "native_receipt.json")
    args.add_argument("--packets", type=int, default=32)
    args.add_argument("--pol", choices=("vh", "vv"), default="vh")
    args.add_argument("--shift-ms", type=int, default=0)
    args.add_argument("--nominal-midpoint-only", action="store_true")
    args.add_argument("--products", nargs="+", choices=tuple(PRODUCTS), default=("A8BD", "0C85"))
    opt = args.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(measure, key, opt.pol, opt.packets, opt.shift_ms,
                            match_swath=not opt.nominal_midpoint_only) for key in opt.products]
    result = {"records": [job.result() for job in jobs], "vessel_scoring_performed": False}
    opt.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
