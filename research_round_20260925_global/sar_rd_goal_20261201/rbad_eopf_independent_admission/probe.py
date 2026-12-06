"""Bounded civilian reference and EOPF public sample inventory audit."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import io
import json
from math import cos, radians
from pathlib import Path
import re
import runpy
import struct
from time import sleep
from urllib.parse import quote
import zlib

import requests
from shapely.geometry import Point
from shapely.ops import transform


HERE = Path(__file__).resolve().parent
sources = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))
parse, registry, utc = (sources[name] for name in ("parse", "registry", "utc"))


ZENODO = "https://zenodo.org/api/records/16936465"
STAC = "https://stac.core.eopf.eodc.eu/collections"
GTFS = "https://storage.googleapis.com/parquet.gtfsrt.io/inventory.json"
ARCHIVE = "Raw Aggregated Frames Data.zip"
TAIL_LENGTH = 65_536
CSV_LIMIT = 1_100_000
PORTS = {
    "Astipalea": (26.3589, 36.5487),
    "Kalimnos": (26.983, 36.9478),
    "Kastelorizo": (29.5919, 36.1501),
    "Kos": (27.2955, 36.8950),
    "Lavrio": (24.0574, 37.7107),
    "Leros": (26.8523, 37.1312),
    "Lipsi": (26.7631, 37.2979),
    "Nisiros": (27.1261, 36.6138),
    "Patmos": (26.5481, 37.3226),
    "Piraeus": (23.6358, 37.9438),
    "Rhodes": (28.2341, 36.4467),
    "Symi": (27.8395, 36.6186),
    "Tilos": (27.3881, 36.4180),
}


@dataclass(frozen=True)
class Member:
    name: str
    method: int
    crc: int
    compressed: int
    uncompressed: int
    local_offset: int
    dos_date: int

    @property
    def port(self):
        return self.name.split("/")[2]


def fetch(url, maximum, bounds=None, expected_total=None):
    for attempt in range(3):
        try:
            return fetch_once(url, maximum, bounds, expected_total)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def fetch_once(url, maximum, bounds, expected_total):
    headers = {"Accept-Encoding": "identity"}
    if bounds is not None:
        lo, hi = bounds
        headers["Range"] = f"bytes={lo}-{hi}"
    with requests.get(
        url, headers=headers, auth=lambda req: req, timeout=(8, 24), stream=True,
    ) as response:
        response.raise_for_status()
        if bounds is not None:
            expected = f"bytes {lo}-{hi}/{expected_total}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not supply the exact bounded bytes")
        payload = response.raw.read(maximum + 1, decode_content=True)
        status = response.status_code
    if len(payload) > maximum or (bounds is not None and len(payload) != hi - lo + 1):
        raise ValueError("Incomplete or oversized public response")
    return payload, {
        "bytes": len(payload), "http": status, "sha256": sha256(payload).hexdigest(),
    }


def archive_bytes(url, size, offset, length, maximum):
    if not 0 <= offset < offset + length <= size or length > maximum:
        raise ValueError("Public archive request exceeds the declared bound")
    return fetch(url, length, (offset, offset + length - 1), size)


def central_directory(url, size):
    tail, tail_receipt = archive_bytes(url, size, size - TAIL_LENGTH, TAIL_LENGTH, TAIL_LENGTH)
    end = tail.rfind(b"PK\x06\x06")
    if end < 0:
        raise ValueError("Raw archive ZIP64 directory is absent")
    _, _, _, _, disk, cd_disk, on_disk, count, length, offset = struct.unpack_from(
        "<4sQHHIIQQQQ", tail, end,
    )
    if (disk, cd_disk, on_disk) != (0, 0, count):
        raise ValueError("Unexpected multi-disk ZIP")
    return (count, *archive_bytes(url, size, offset, length, 300_000), tail_receipt)


def central_members(raw, count):
    position = 0
    for _ in range(count):
        fields = struct.unpack_from("<4s6H3I5H2I", raw, position)
        if fields[0] != b"PK\x01\x02":
            raise ValueError("ZIP directory member mismatch")
        name_len, extra_len, comment_len = fields[10:13]
        name_start = position + 46
        extra_start = name_start + name_len
        extra_end = extra_start + extra_len
        name = raw[name_start:extra_start].decode("utf8")
        values = [fields[9], fields[8], fields[-1]]
        while extra_start < extra_end:
            tag, length = struct.unpack_from("<HH", raw, extra_start)
            if tag == 1:
                cursor = extra_start + 4
                for i, value in enumerate(values):
                    if value == 0xffffffff:
                        values[i] = struct.unpack_from("<Q", raw, cursor)[0]
                        cursor += 8
            extra_start += length + 4
        position = extra_end + comment_len
        yield Member(name, fields[4], fields[7], values[1], values[0], values[2], fields[6])
    if position != len(raw):
        raise ValueError("ZIP index has trailing bytes")


def sample_session(url, size, member):
    if member.method not in (0, 8) or member.uncompressed > 8_000_000:
        raise ValueError("Unexpected source compression or sample size")
    header, header_receipt = archive_bytes(url, size, member.local_offset, 30, 30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError(f"Unexpected ZIP local header for {member.name}")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    offset = member.local_offset + 30 + name_len + extra_len
    encoded, source_receipt = archive_bytes(url, size, offset, member.compressed, CSV_LIMIT)
    data = zlib.decompress(encoded, -15) if member.method == 8 else encoded
    if len(data) != member.uncompressed or zlib.crc32(data) != member.crc:
        raise ValueError("ZIP member length or checksum incorrect")
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    fields = next(reader)
    clock_column = next((i for i, v in enumerate(fields) if "time" in v.lower()), None)
    if clock_column is None:
        raise ValueError("The manifest CSV has no time column")
    clock_values = [row[clock_column] for row in reader if len(row) == len(fields)]
    if not clock_values:
        raise ValueError("No session data rows")
    first, last = min(clock_values), max(clock_values)
    iso_dates = set()
    for value in clock_values:
        match = re.match(r"^(\d{4}-\d{2}-\d{2})(?:T|\s)", value)
        if match:
            iso_dates.add(match[1])
    epoch_values = []
    for value in clock_values:
        try:
            t = float(value)
        except ValueError:
            continue
        if 1_400_000_000 <= t <= 1_900_000_000:
            epoch_values.append(t)
    return {
        "port": member.port, "dataset_member": member.name, "header": fields,
        "rows": len(clock_values), "clock_first_lexical": first, "clock_last_lexical": last,
        "contains_iso_dates": sorted(iso_dates), "unix_epoch_seconds_count": len(epoch_values),
        "crc32": f"{member.crc:08x}", "compressed_receipt": source_receipt,
        "zip_header_receipt": header_receipt,
    }


def dos_day(value):
    return date(1980 + (value >> 9), (value >> 5) & 15, value & 31)


def possible_ports(footprints):
    region = Point(26.5, 37).buffer(7)
    result = []
    for name, geometry in sorted(footprints.items()):
        if not region.intersects(geometry):
            continue
        ports = {}
        for port, (lon, lat) in PORTS.items():
            east_scale = 111.2 * cos(radians(lat))

            def project(x, y):
                return (x - lon) * east_scale, (y - lat) * 111.2

            distance = transform(project, geometry).distance(Point(0, 0))
            if distance <= 10:
                ports[port] = round(distance, 3)
        if ports:
            result.append((name, ports))
    return result


def rbad(footprints):
    payload, record_receipt = fetch(ZENODO, 30_000)
    record = json.loads(payload)
    file, = [item for item in record["files"] if item["key"] == ARCHIVE]
    url = f"https://zenodo.org/records/{record['id']}/files/{quote(ARCHIVE)}?download=1"
    size = file["size"]
    count, central, directory_receipt, tail_receipt = central_directory(url, size)
    entries = list(central_members(central, count))
    csv_members = [item for item in entries if item.name.endswith(".csv")]
    if set(PORTS) != {item.port for item in csv_members} or not csv_members:
        raise ValueError("Published ports differ from pre-screen gazetteer")
    spatial_candidates = possible_ports(footprints)
    possible_days = Counter(dos_day(item.dos_date).isoformat() for item in csv_members)
    relevant = tuple(sorted({port for _, ports in spatial_candidates for port in ports}))
    sample_ports = tuple(dict.fromkeys(("Astipalea", *relevant)))
    selected = [
        min(
            (item for item in csv_members if item.port == port and item.name.split("/")[1] == "Arrival"),
            key=lambda item: (item.compressed, item.name),
        )
        for port in sample_ports
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        eligible = [item for item in selected if 0 < item.uncompressed <= 8_000_000
                    and 0 < item.compressed <= CSV_LIMIT and item.method in (0, 8)]
        samples = list(pool.map(lambda item: sample_session(url, size, item), eligible))
    return {
        "record": record_receipt, "archive": size, "entries_including_directories": count,
        "csv_sessions": len(csv_members), "videos": sum(item.name.endswith(".mp4") for item in entries),
        "ports": sorted(PORTS), "central_directory": directory_receipt, "range_tail": tail_receipt,
        "archive_modification_days": [min(possible_days), max(possible_days)],
        "archive_modification_days_count": len(possible_days),
        "footprints_near_named_ports": [
            {"raw_product": name, "ports": ports} for name, ports in spatial_candidates
        ],
        "crc_valid_session_samples": samples,
        "omitted_samples_out_of_bounds": [item.port for item in selected if item not in eligible],
    }


def eopf_and_gtfs(footprints):
    with ThreadPoolExecutor(max_workers=2) as pool:
        stac = pool.submit(fetch, STAC, 160_000)
        gtfs = pool.submit(fetch, GTFS, 70_000)
        stac_body, stac_receipt = stac.result()
        gtfs_body, gtfs_receipt = gtfs.result()
    catalog = json.loads(stac_body)
    ids = sorted(item["id"] for item in catalog["collections"])
    if any(link.get("rel") == "next" for link in catalog.get("links", [])):
        raise ValueError("EOPF collections list is incomplete")
    feeds = json.loads(gtfs_body)
    ferry = [{
        "agency": x["agency_name"], "position_date_min": x["date_min"],
        "position_date_max": x["date_max"], "records_in_public_inventory": x["total_records"],
    } for x in feeds if x["feed_type"] == "vehicle_positions"
        and "ferr" in (x["agency_name"] + " " + (x["system_name"] or "")).lower()]
    dates = [utc(parse(name)[1]).date() for name in footprints]
    candidates = sum(
        any(date.fromisoformat(x["position_date_min"]) <= day <= date.fromisoformat(x["position_date_max"]) for x in ferry)
        for day in dates
    )
    return {
        "eopf": {
            "receipt": stac_receipt, "all_collection_ids": ids,
            "sentinel_1_collection_ids": [i for i in ids if i.startswith("sentinel-1")],
            "sentinel_1_level_0_ids": [i for i in ids if i.startswith("sentinel-1") and "-l0-" in i],
        },
        "gtfs": {
            "inventory": gtfs_receipt, "all_feeds": len(feeds), "explicit_ferry_position_feeds": ferry,
            "rfinject_dates": [min(dates).isoformat(), max(dates).isoformat()],
            "radar_products_with_temporal_overlap": candidates,
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    footprints = registry(args.catalog_cache)
    with ThreadPoolExecutor(max_workers=2) as pool:
        dock = pool.submit(rbad, footprints)
        archives = pool.submit(eopf_and_gtfs, footprints)
        answer = {"rfinject_nominal_raw_items": len(footprints), "rbad": dock.result(), **archives.result()}
    answer.update(independent_acceptance_scored=False, scientific_raw_echo_read_bytes=0)
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        json.dump(answer, output, ensure_ascii=False, sort_keys=True, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()

