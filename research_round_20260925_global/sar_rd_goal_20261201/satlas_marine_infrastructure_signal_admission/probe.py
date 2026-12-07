"""Bounded anonymous inspection of the original AI2 optical-label ZIP."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import zlib

import requests


ARCHIVE = "https://ai2-public-datasets.s3.amazonaws.com/satlas/satlas-dataset-marine-infrastructure-v1.zip"
CATALOGUE = "https://huggingface.co/api/datasets?author=opensar-insight&limit=50"
MAX_SUFFIX = 65_557
MAX_INDEX = 10_000_000
MAX_MEMBER_PREFIX = 4_096
SAMPLE_COUNT = 12
UTC_OR_PRODUCT = re.compile(r"\bS2[AB]_MSI|20[12]\d[-]?[01]\d[-]?[0-3]\d[T _][0-2]\d", re.I)


def get(url, cap, range_value=None, cache_key=None):
    headers = {"Accept-Encoding": "identity"}
    if range_value:
        headers["Range"] = range_value
    params = {"directory": cache_key} if cache_key else None
    with requests.get(url, params=params, headers=headers, stream=True,
                      auth=lambda req: req, timeout=(8, 25)) as response:
        expected = 206 if range_value else 200
        if response.status_code != expected:
            raise RuntimeError(f"{url} returned HTTP {response.status_code}, expected {expected}")
        payload = response.raw.read(cap + 1, decode_content=True)
        if len(payload) > cap:
            raise ValueError(f"response exceeded cap {cap}")
        receipt = {"status": expected, "bytes": len(payload)}
        if range_value:
            receipt["content_range"] = response.headers["Content-Range"]
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", receipt["content_range"])
            if not match or int(match[2]) - int(match[1]) + 1 != len(payload):
                raise ValueError("invalid Content-Range")
            if range_value.startswith("bytes=-"):
                if int(match[2]) + 1 != int(match[3]):
                    raise ValueError("response did not reach archive tail")
            elif range_value != f"bytes={match[1]}-{match[2]}":
                raise ValueError("response range differs from request")
        return payload, receipt


@dataclass(frozen=True)
class Entry:
    name: str
    method: int
    crc: int
    compressed: int
    offset: int


def directory(payload):
    cursor = 0
    while cursor < len(payload):
        row = struct.unpack_from("<4s6H3I5H2I", payload, cursor)
        if row[0] != b"PK\x01\x02":
            raise ValueError("invalid central file entry")
        name_size, extra_size, comment_size = row[10:13]
        start = cursor + 46
        name = payload[start:start + name_size].decode("utf-8")
        extra = payload[start + name_size:start + name_size + extra_size]
        compressed, uncompressed, offset = row[8], row[9], row[16]
        if compressed == 0xffffffff or uncompressed == 0xffffffff or offset == 0xffffffff:
            extra_cursor = 0
            while extra_cursor < len(extra):
                tag, size = struct.unpack_from("<HH", extra, extra_cursor)
                extra_cursor += 4
                if tag == 1:
                    values = iter(struct.unpack_from(f"<{size // 8}Q", extra, extra_cursor))
                    if uncompressed == 0xffffffff:
                        uncompressed = next(values)
                    if compressed == 0xffffffff:
                        compressed = next(values)
                    if offset == 0xffffffff:
                        offset = next(values)
                    break
                extra_cursor += size
        yield Entry(name, row[4], row[7], compressed, offset)
        cursor = start + name_size + extra_size + comment_size


def member(entry, kind):
    end = entry.offset + MAX_MEMBER_PREFIX - 1
    body, receipt = get(ARCHIVE, MAX_MEMBER_PREFIX, f"bytes={entry.offset}-{end}",
                        cache_key=f"satlas-v1-member-{entry.offset}")
    local = struct.unpack_from("<4s5H3I2H", body)
    filename_end = 30 + local[-2]
    if local[0] != b"PK\x03\x04" or body[30:filename_end].decode() != entry.name:
        raise ValueError("local ZIP path differs from central entry")
    start = filename_end + local[-1]
    if entry.method not in {0, 8}:
        raise ValueError("unexpected compression method")
    data = body[start:start + entry.compressed]
    if entry.method == 8:
        data = zlib.decompressobj(-15).decompress(data, 16_384)
    if kind == "label":
        if zlib.crc32(data) != entry.crc:
            raise ValueError("label is truncated or fails central CRC")
        return json.loads(data), receipt
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or data[12:16] != b"IHDR":
        raise ValueError("invalid real PNG signature")
    width, height, bits, color = struct.unpack_from(">IIBB", data, 16)
    cursor = 8
    chunks = []
    while cursor + 8 <= len(data):
        size, tag = struct.unpack_from(">I4s", data, cursor)
        chunks.append(tag.decode())
        if tag == b"IDAT":
            break
        cursor += 12 + size
    return {"width": width, "height": height, "bit_depth": bits,
            "color_type": color, "chunks_up_to_first_IDAT": chunks}, receipt


def main(output):
    tail, tail_receipt = get(ARCHIVE, MAX_SUFFIX, f"bytes=-{MAX_SUFFIX}")
    marker = tail.rfind(b"PK\x06\x06")
    if marker == -1:
        raise ValueError("ZIP64 end of central directory missing")
    zip64 = struct.unpack_from("<4sQ2H2I4Q", tail, marker)
    entry_count, size, offset = zip64[-3:]
    if size > MAX_INDEX:
        raise ValueError("central directory exceeds registered cap")
    data, index_receipt = get(ARCHIVE, size, f"bytes={offset}-{offset + size - 1}",
                              cache_key="satlas-v1")
    entries = list(directory(data))
    if len(entries) != entry_count:
        raise ValueError("entry count differs from ZIP64 header")
    labels = sorted((entry for entry in entries if entry.name.endswith("/gt.json")),
                    key=lambda entry: entry.name)
    names = {entry.name: entry for entry in entries}
    chosen = [labels[(2 * i + 1) * len(labels) // (2 * SAMPLE_COUNT)] for i in range(SAMPLE_COUNT)]
    first_root = chosen[0].name.rsplit("/", 1)[0]
    image_id = first_root.rsplit("_", 1)[1]
    example_png = names[f"{first_root}/images/{image_id}/tci.png"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        label_futures = [pool.submit(member, entry, "label") for entry in chosen]
        png_future = pool.submit(member, example_png, "png")
        catalogue_future = pool.submit(get, CATALOGUE, 100_000)
        samples, label_receipts = zip(*(future.result() for future in label_futures))
        png, png_receipt = png_future.result()
        catalogue_data, catalogue_receipt = catalogue_future.result()
    categories = Counter()
    patches_with = Counter()
    sizes = Counter()
    for sample in samples:
        if not isinstance(sample, list):
            raise ValueError("unexpected GT container")
        patch_categories = set()
        for x1, y1, x2, y2, category in sample:
            categories[category] += 1
            patch_categories.add(category)
            sizes[f"{x2 - x1}x{y2 - y1}"] += 1
        patches_with.update(patch_categories)
    types = Counter("directory" if entry.name.endswith("/") else Path(entry.name).suffix
                    for entry in entries)
    result = {
        "archive": ARCHIVE,
        "source_doc_commit": "c8b9aa5d4acdd3e4f58eb7cbb28ac18bb12c985f",
        "archive_tail": tail_receipt,
        "archive_index": index_receipt,
        "zip64_entries": entry_count,
        "member_types": dict(types),
        "member_paths_with_utc_or_sentinel2_product_token": sum(
            bool(UTC_OR_PRODUCT.search(entry.name)) for entry in entries),
        "patches_with_32_hex_source_key": sum(bool(re.fullmatch(
            r"\d+_\d+_[0-9a-f]{32}/gt\.json", label.name)) for label in labels),
        "label_probe": {
            "selection": "lexical paths, midpoints of twelve equal-sized rank intervals",
            "crc_verified_labels": len(samples),
            "range_statuses": dict(Counter(rec["status"] for rec in label_receipts)),
            "transfer_bytes": sum(rec["bytes"] for rec in label_receipts),
            "object_counts": dict(categories),
            "patches_with_category": dict(patches_with),
            "patches_without_label_rows": sum(not sample for sample in samples),
            "box_dimensions_pixels": dict(sizes),
            "utc_or_sentinel2_product_token_count": sum(
                bool(UTC_OR_PRODUCT.search(json.dumps(sample))) for sample in samples),
        },
        "current_tci_probe": {**png, "transfer": png_receipt},
        "opensar_public_org_catalogue": {
            "url": CATALOGUE, "transfer": catalogue_receipt,
            "datasets": sorted(item["id"] for item in json.loads(catalogue_data)),
        },
        "admission": {"new_certified_whole_sea_mothers": 0,
                      "new_formal_scoring_area_km2": 0,
                      "matching_acquisition_utc_verified": False,
                      "native_sar_bytes_read_from_this_archive": 0},
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
