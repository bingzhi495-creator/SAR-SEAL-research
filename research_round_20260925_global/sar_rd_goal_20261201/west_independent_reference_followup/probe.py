"""Bounded checks of civil-reference archives. Saves only aggregate metadata."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from io import StringIO, SEEK_CUR, SEEK_END, SEEK_SET
import json
from pathlib import Path
import re
import struct
import sys
from urllib.parse import urljoin
from zipfile import ZipFile
import zlib

import requests
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "new_public_reference_intake"))
from check_overlap import read_inventory, timestamp

DMA = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/"
HOSS = "https://zenodo.org/records/15751352/files/HOSS.zip?download=1"
OPTICAL = "https://maxar-opendata.s3.amazonaws.com/events/catalog.json"
OPTICAL_NEW = "https://vantor-opendata.s3.amazonaws.com/events/catalog.json"
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
REGIONS = {"Denmark_coarse_search": [7.5, 54.2, 15.7, 58.3],
           "Caribbean_coarse_search": [-100, 5, -50, 33],
           "Taiwan_coarse_search": [118.0, 21.5, 123.0, 26.7]}
DATES = ("2024-04-03", "2024-10-26")
OPTICAL_EVENTS = ("Hurricane-Ian-9-26-2022", "Hurricane-Idalia-Florida-Aug23",
                  "HurricaneHelene-Oct24", "HurricaneMilton-Oct24")


class ArchiveBytes:
    """Seek in selected named public files, limiting transferred bytes."""
    def __init__(self, url, limit):
        self.url = url
        self.limit = limit
        self.offset = 0
        self.received = 0
        self.validated_ranges = 0
        self.length = None
        self.range(0, 1)

    def range(self, start, stop):
        count = stop - start
        if count <= 0:
            return b""
        if count > self.limit - self.received:
            raise ValueError("Archive probe byte budget reached")
        headers = {"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity"}
        with requests.get(self.url, headers=headers, stream=True, timeout=12) as response:
            if response.status_code != 206:
                raise ValueError(f"Expected HTTP 206, got {response.status_code}")
            prefix, size = response.headers["Content-Range"].split("/")
            if prefix != f"bytes {start}-{stop-1}":
                raise ValueError(f"Unexpected server range: {prefix}")
            if self.length is not None and int(size) != self.length:
                raise ValueError("Object size changed during range requests")
            self.length = int(size)
            content = response.raw.read(count + 1)
        if len(content) != count:
            raise ValueError("Byte range length mismatch")
        self.received += count
        self.validated_ranges += 1
        return content

    def seek(self, position, whence=SEEK_SET):
        if whence == SEEK_SET:
            self.offset = position
        elif whence == SEEK_CUR:
            self.offset += position
        elif whence == SEEK_END:
            self.offset = self.length + position
        return self.offset

    def tell(self):
        return self.offset

    def read(self, count=-1):
        stop = self.length if count == -1 else min(self.length, self.offset + count)
        content = self.range(self.offset, stop)
        self.offset += len(content)
        return content

    def seekable(self):
        return True

    def receipt(self):
        return dict(url=self.url, object_bytes=self.length, received_bytes=self.received,
                    verified_http_206_ranges=self.validated_ranges)


def get_json(url, cap):
    with requests.get(url, stream=True, timeout=12) as response:
        response.raise_for_status()
        raw = response.raw.read(cap + 1, decode_content=True)
    if len(raw) > cap:
        raise ValueError("Public catalogue byte budget reached")
    return json.loads(raw), len(raw)


def labelled_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def local_product_extent(entries):
    return {key: (timestamp(key.split("_")[5]), timestamp(key.split("_")[6]),
                  unary_union([Polygon(points).buffer(0) for points in metadata["points"]]))
            for key, metadata in entries.items()}


def regional_inventory(items):
    out = {}
    for name, rect in REGIONS.items():
        matches = [(start, end) for start, end, footprint in items.values()
                   if footprint.intersection(box(*rect)).area > 0]
        out[name] = dict(screen_bbox=rect, intersecting_nominal_catalogue_products=len(matches),
                         matched_time_spans_utc=[(a.isoformat(), b.isoformat()) for a,b in sorted(matches)])
    return out


def hoss_manifest():
    remote = ArchiveBytes(HOSS, 2 << 20)
    with ZipFile(remote) as archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        text_receipts = []
        for item in infos:
            name = Path(item.filename)
            if name.suffix.lower() not in {".csv", ".json", ".xml", ".txt", ".gpkg", ".shp"} or "__macosx" in str(name).lower():
                continue
            assert item.file_size < 128 << 10
            sample = archive.read(item).decode("utf-8", errors="replace")
            text_receipts.append(dict(name=name.name, expanded_bytes=item.file_size, lines=len(sample.splitlines()),
                                      dates_or_clock_tokens=len(re.findall(
                                          r"\b(?:20\d{2}[-/]\d{2}[-/]\d{2}|\d{2}:\d{2}:\d{2})\b", sample)),
                                      contains_parent_product_key="S1A_" in sample or "S1B_" in sample))
    files = [Path(info.filename) for info in infos]
    extensions = dict(Counter(name.suffix.lower() for name in files))
    return dict(**remote.receipt(), non_directory_members=len(files), extensions=extensions,
                contains_member_with_safe_acquisition_token=sum("S1A_" in str(name) or "S1B_" in str(name) for name in files),
                manifest_like_members=text_receipts)


def dma_prefix(day, start, end):
    remote = ArchiveBytes(urljoin(DMA, f"aisdk-{day}.zip"), 1 << 20)
    with ZipFile(remote) as archive:
        infos = archive.infolist()
        members = [info for info in infos if info.filename.lower().endswith(".csv")]
        assert len(members) == 1
        member = members[0]
    local = remote.range(member.header_offset, member.header_offset + 30)
    assert local[:4] == b"PK\x03\x04"
    name_size, extra_size = struct.unpack_from("<HH", local, 26)
    data_start = member.header_offset + 30 + name_size + extra_size
    amount = min(512 << 10, member.compress_size)
    prefix = remote.range(data_start, data_start + amount)
    assert member.compress_type == 8
    plain = zlib.decompressobj(-15).decompress(prefix, 16 << 20)
    chunk = plain[:plain.rfind(b"\n") + 1]
    values = list(csv.reader(StringIO(chunk.decode("utf-8-sig"))))
    headers = [x.strip().lstrip("#").strip() for x in values[0]]
    index = headers.index("Timestamp")
    stamps = [datetime.strptime(row[index].strip(), "%d/%m/%Y %H:%M:%S").replace(tzinfo=timezone.utc)
              for row in values[1:] if len(row) == len(headers)]
    return dict(**remote.receipt(), archive_member_count=len(infos), csv_member_count=len(members),
                csv_member_compression="DEFLATE", compressed_csv_member_bytes=member.compress_size,
                expanded_csv_member_bytes=member.file_size, time_partition_between_zip_members=False,
                fields=headers, complete_prefix_rows=len(stamps), prefix_time_min_utc=min(stamps).isoformat(),
                prefix_time_max_utc=max(stamps).isoformat(),
                prefix_rows_in_radar_interval=sum(start <= t <= end for t in stamps))


def optical_catalogues(items):
    results = {}
    for catalogue in (OPTICAL, OPTICAL_NEW):
        content, count = get_json(catalogue, 32 << 10)
        children = [link for link in content["links"] if link["rel"] == "child"]
        receipt = dict(url=catalogue, received_bytes=count, event_count=len(children), event_extent_checks={})
        for link in children:
            if not any(f"/{event}/" in link["href"] for event in OPTICAL_EVENTS):
                continue
            target = urljoin(catalogue, link["href"])
            collection, transferred = get_json(target, 1 << 20)
            extent = collection["extent"]
            space = unary_union([box(*bbox) for bbox in extent["spatial"]["bbox"]])
            span = [(labelled_utc(pair[0]), labelled_utc(pair[1])) for pair in extent["temporal"]["interval"]]
            meta = [(a, b) for a, b, shape in items.values() if shape.intersection(space).area > 0]
            receipt["event_extent_checks"][collection["id"]] = dict(
                url=target, received_bytes=transferred, catalogue_licence=collection.get("license"),
                spatial_matches=len(meta), spatial_and_temporal_envelope_matches=sum(
                    any(a <= end and b >= start for start, end in span) for a, b in meta))
        results[catalogue] = receipt
    return results


def level_one_products(items):
    receipts = {}
    categories = {"SLC": "Level-1 SLC", "GRD_HD": "Level-1 GRD"}
    for name, (begin, end, _) in items.items():
        date_token, orbit, data_take = name.split("_")[5], int(name.split("_")[7]), name.split("_")[8]
        if date_token not in {"20240403T052434", "20241026T050838"}:
            continue
        products = {}
        for tag, description in categories.items():
            params = dict(platform="Sentinel-1A", processingLevel=tag, absoluteOrbit=orbit,
                          start=(begin - timedelta(seconds=3)).isoformat(),
                          end=(end + timedelta(seconds=3)).isoformat(), output="json")
            prepared = requests.Request("GET", ASF, params=params).prepare()
            groups, count = get_json(prepared.url, 256 << 10)
            matches = [row["granuleName"] for group in groups for row in group
                       if row["granuleName"].startswith("S1A_IW_") and row["absoluteOrbit"] == orbit
                       and row["granuleName"].split("_")[-2] == data_take
                       and labelled_utc(row["startTime"]) <= end and labelled_utc(row["stopTime"]) >= begin]
            products[tag] = dict(level=description, query=prepared.url, response_bytes=count, matches=sorted(set(matches)))
        receipts[begin.date().isoformat()] = dict(level_zero_mother=name, same_orbit_and_data_take_level_one=products)
    return receipts


def run(catalogue):
    times, entries = read_inventory(catalogue)
    products = local_product_extent(entries)
    regional = regional_inventory(products)
    danish = {}
    for raw_start, raw_end in regional["Denmark_coarse_search"]["matched_time_spans_utc"]:
        start, end = labelled_utc(raw_start), labelled_utc(raw_end)
        name = start.date().isoformat()
        if name in DATES:
            danish[name] = dma_prefix(name, start, end)
    assert set(danish) == set(DATES)
    return dict(rfinject_products=len(times), with_published_footprints=len(products), regional_search=regional,
                danish_official_archive=danish, hoss_release_structure=hoss_manifest(),
                sampled_official_optical_collections=optical_catalogues(products),
                radar_product_catalogue=level_one_products(products),
                no_individual_positions_or_identity_output=True, radar_science_bytes_read=0,
                bulk_optical_bytes_read=0, formal_confirmation_scored=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_public_catalogue", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "availability.json")
    args = cli.parse_args()
    results = run(args.ordinary_public_catalogue)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
