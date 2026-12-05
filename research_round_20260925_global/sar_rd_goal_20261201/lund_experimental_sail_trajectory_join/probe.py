"""Compare official experimental-sail GPS samples with validated public Sentinel-1 IW footprints."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
from itertools import groupby
import json
from pathlib import Path
import re
import struct
import zipfile
import zlib

import requests
from shapely import covers, points
from shapely.geometry import Polygon, shape


CATALOGUE = "https://zenodo.org/api/records/15462400"
ZIP = f"{CATALOGUE}/files/Jarrett_tracks_log.zip/content"
ARCHIVE_SIZE = 11_999_261
ROOT = "Zenodo_shps/"
SHAPE_MEMBER = "Jarrett_GPS_tracks_all_sails.shp"
TABLE_MEMBER = "Jarrett_GPS_tracks_all_sails.dbf"
MAX_COMPRESSED_TABLE = 6_900_000
FIRST_RESEARCH_YEAR = 2020
LAST_RESEARCH_YEAR = 2025


def sha(body):
    return hashlib.sha256(body).hexdigest()


class PublicClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.auth = lambda request: request
        self.reads = []

    def metadata(self):
        with self.session.get(CATALOGUE, stream=True, timeout=(10, 24)) as response:
            body = response.raw.read(60_001, decode_content=True)
            if response.status_code != 200 or len(body) > 60_000:
                raise RuntimeError("Published metadata fetch failed")
        self.reads.append({"url": CATALOGUE, "status": 200, "read_bytes": len(body), "sha256": sha(body)})
        return json.loads(body)

    def span_response(self, start, stop):
        response = self.session.get(
            ZIP,
            headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=(10, 32),
        )
        declared = f"bytes {start}-{stop}/{ARCHIVE_SIZE}"
        if response.status_code != 206 or response.headers.get("Content-Range") != declared:
            response.close()
            raise RuntimeError(f"Expected archive range {declared}")
        return response

    def span(self, start, stop):
        with self.span_response(start, stop) as response:
            body = response.raw.read(stop - start + 2)
        if len(body) != stop - start + 1:
            raise RuntimeError("ZIP range returned incorrect body length")
        self.reads.append({"url": ZIP, "status": 206, "range": [start, stop], "read_bytes": len(body), "sha256": sha(body)})
        return body


def archive_index(client):
    tail_size = 65_536
    tail = client.span(ARCHIVE_SIZE - tail_size, ARCHIVE_SIZE - 1)
    # EOCD still refers to the original file offsets. ZipFile uses them to
    # calculate the archive's prefix adjustment in this bounded tail.
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        infos = archive.infolist()
    return {
        info.filename.removeprefix(ROOT): {
            "member": info.filename,
            "compressed_size": info.compress_size,
            "size": info.file_size,
            "crc": info.CRC,
            "header_byte": info.header_offset + ARCHIVE_SIZE - tail_size,
        }
        for info in infos
        if info.compress_type == zipfile.ZIP_DEFLATED
    }


def member_payload(client, info):
    offset = info["header_byte"]
    prefix = client.span(offset, offset + 511)
    sign, _version, _flags, method, *_unused, length, extra = struct.unpack_from("<4s5H3I2H", prefix)
    if sign != b"PK\x03\x04" or method != zipfile.ZIP_DEFLATED:
        raise RuntimeError("ZIP local header does not match the archive index")
    if prefix[30 : 30 + length].decode() != info["member"]:
        raise RuntimeError("ZIP member path mismatch")
    return offset + 30 + length + extra


def complete_member(client, info, cap):
    if info["compressed_size"] > cap:
        raise RuntimeError("Compressed ZIP member is too large")
    start = member_payload(client, info)
    packed = client.span(start, start + info["compressed_size"] - 1)
    body = zlib.decompress(packed, -15)
    if len(body) != info["size"] or zlib.crc32(body) != info["crc"]:
        raise RuntimeError("Published ZIP member CRC or size mismatch")
    return body


def parsed_shape(body):
    if struct.unpack_from("<I", body, 32)[0] != 1:
        raise RuntimeError("Expected a point shapefile")
    coords = []
    for offset in range(100, len(body), 28):
        index, record_size = struct.unpack_from(">II", body, offset)
        point_type, lon, lat = struct.unpack_from("<Idd", body, offset + 8)
        if index != len(coords) + 1 or record_size != 10 or point_type != 1:
            raise RuntimeError("Unexpected point record alignment")
        coords.append((lon, lat))
    return points(coords)


def load_acquisitions(cache):
    parent_shapes = {}
    receipts = {}
    for path in sorted(cache.glob("cmr[0-9]*.json")):
        body = path.read_bytes()
        receipts[path.name] = sha(body)
        for parent, record in json.loads(body).items():
            parent_shapes[parent] = Polygon(record["points"][0]).buffer(0)
    path = cache / "cdse_20250331T094256.json"
    body = path.read_bytes()
    receipts[path.name] = sha(body)
    for record in json.loads(body)["value"]:
        parent_shapes[record["Name"].removesuffix(".SAFE")] = shape(record["GeoFootprint"])
    if len(parent_shapes) != 145:
        raise RuntimeError("Unexpected validated public parent catalogue scope")
    return parent_shapes, receipts


def source_time_range(metadata):
    text = metadata["metadata"]["description"]
    if not re.search(r"2020\s*[-–]\s*2025", text):
        raise RuntimeError("Published source study-year restriction changed")
    return FIRST_RESEARCH_YEAR, LAST_RESEARCH_YEAR


def table_layout(body):
    rows, header_size, row_size = struct.unpack_from("<IHH", body, 4)
    if header_size > len(body):
        raise RuntimeError("DBF field descriptors not fully received")
    offset = 1
    fields = {}
    for address in range(32, header_size - 1, 32):
        label = body[address : address + 11].split(b"\0")[0].decode("ascii")
        length = body[address + 16]
        fields[label] = slice(offset, offset + length)
        offset += length
    if offset != row_size or "DateTime_1" not in fields:
        raise RuntimeError("DBF row width or clock column unavailable")
    return rows, header_size, row_size, fields


def select_clocks(client, info, wanted, expected_count):
    if not wanted:
        return {}, None
    payload = member_payload(client, info)
    end = payload + min(info["compressed_size"], MAX_COMPRESSED_TABLE) - 1
    stream = zlib.decompressobj(-15)
    digest = hashlib.sha256()
    decoded = b""
    consumed = 0
    next_address = 0
    field = None
    cursor = 0
    result = {}
    with client.span_response(payload, end) as response:
        while cursor < len(wanted):
            data = response.raw.read(65_536)
            if not data:
                break
            consumed += len(data)
            digest.update(data)
            decoded += stream.decompress(data)
            if field is None:
                count, header, row_size, fields = table_layout(decoded)
                if count != expected_count:
                    raise RuntimeError("SHP and DBF row counts differ")
                field = fields["DateTime_1"]
            while cursor < len(wanted):
                row_address = header + wanted[cursor] * row_size
                begin = row_address - next_address
                if begin + row_size > len(decoded):
                    break
                row = decoded[begin : begin + row_size]
                if row[:1] == b" ":
                    label = row[field].strip().decode("ascii")
                    result[wanted[cursor]] = datetime.fromisoformat(label) if label else None
                elif row[:1] == b"*":
                    result[wanted[cursor]] = None
                else:
                    raise RuntimeError("DBF record lost alignment")
                cursor += 1
            if cursor < len(wanted):
                row_address = header + wanted[cursor] * row_size
                drop = min(row_address - next_address, len(decoded))
                decoded = decoded[drop:]
                next_address += drop
    client.reads.append({
        "url": ZIP,
        "status": 206,
        "requested_range": [payload, end],
        "consumed_prefix": [payload, payload + consumed - 1],
        "read_bytes": consumed,
        "sha256": digest.hexdigest(),
    })
    return result, field


def limit_ranges(indices):
    groups = groupby(enumerate(indices), key=lambda pair: pair[1] - pair[0])
    runs = []
    for _, group in groups:
        run = [value for _, value in group]
        runs.append((run[0], run[-1]))
    return runs


def query(cache):
    client = PublicClient()
    catalogue = client.metadata()
    years = source_time_range(catalogue)
    assert catalogue["metadata"]["license"]["id"] == "cc-by-sa-4.0"
    index = archive_index(client)
    projection = complete_member(client, index["Jarrett_GPS_tracks_all_sails.prj"], 2000)
    if b'GEOGCS["GCS_WGS_1984"' not in projection:
        raise RuntimeError("Expected geographic WGS84 shapefile")
    parent_shapes, local_checksums = load_acquisitions(cache)
    coordinates = parsed_shape(complete_member(client, index[SHAPE_MEMBER], 1_500_000))
    targets = {}
    for parent, region in parent_shapes.items():
        members = covers(region, coordinates).nonzero()[0].tolist()
        if members:
            time_strings = re.search(r"_(\d{8}T\d{6})_(\d{8}T\d{6})_", parent).groups()
            start, stop = [
                datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for text in time_strings
            ]
            targets[parent] = (members, start, stop)
    wanted = sorted({
        idx for members, start, _ in targets.values() if years[0] <= start.year <= years[1] for idx in members
    })
    clocks, field = select_clocks(client, index[TABLE_MEMBER], wanted, len(coordinates))
    summaries = []
    for parent, (members, start, stop) in targets.items():
        candidates = [
            (local_time - timedelta(hours=offset)).replace(tzinfo=timezone.utc)
            for idx in members
            if (local_time := clocks.get(idx)) is not None
            for offset in (0, 1, 2, 3)
        ]
        candidate_days = [item.date() for item in candidates]
        closest = min(
            (max((start - item).total_seconds(), (item - stop).total_seconds(), 0) for item in candidates), default=None
        )
        summaries.append({
            "parent": parent,
            "nominal_polygon_point_count": len(members),
            "geographically_matching_contiguous_row_runs": len(limit_ranges(members)),
            "gps_clock_rows_decoded": sum(clocks.get(idx) is not None for idx in members),
            "some_observations_without_checkable_clocks": any(idx not in clocks or clocks[idx] is None for idx in members)
                and years[0] <= start.year <= years[1],
            "acquisition_outside_published_study_years": not years[0] <= start.year <= years[1],
            "earliest_possible_utc_date": min(candidate_days).isoformat() if candidate_days else None,
            "latest_possible_utc_date": max(candidate_days).isoformat() if candidate_days else None,
            "minimum_time_gap_any_tested_offset_seconds": closest,
            "gps_timestamps_in_acquisition_window_under_any_offset": sum(start <= item <= stop for item in candidates),
        })
    return {
        "archive_index": {member: index[member] for member in (SHAPE_MEMBER, TABLE_MEMBER)},
        "research_years_in_published_metadata": list(years),
        "license": "CC BY-SA 4.0",
        "ordinary_parent_count": len(parent_shapes),
        "ordinary_parent_metadata_sha256": local_checksums,
        "full_shape_point_count": len(coordinates),
        "dbf_clock_field": "DateTime_1" if field else None,
        "tested_utc_conversion_local_offsets_hours": [0, 1, 2, 3],
        "spatially_intersecting_parent_count": len(targets),
        "candidate_pairs": summaries,
        "rows_requested_for_time": len(wanted),
        "rows_decoded": sum(clock is not None for clock in clocks.values()),
        "chapter_limit_actual_seafaring_platforms_only": True,
        "body_bytes_read": sum(item["read_bytes"] for item in client.reads),
        "read_receipts": client.reads,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(query(args.catalogue_cache), indent=2) + "\n", encoding="utf-8")
