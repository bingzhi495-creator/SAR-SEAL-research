"""Read public RAR5 quick-open names and provenance without downloading image members."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from urllib.parse import quote, urlsplit
from zlib import crc32

import requests


HERE = Path(__file__).resolve().parent
DOI = "https://doi.org/10.7910/DVN/0NUWST"
DATAONE_SHA = "9979b4ce4ce553cf710c715b91627d461fa751ab594b4c98a4fd23eb9c2ec08a"
DATAONE = "https://cn.dataone.org/cn/v2/object/" + quote("sha256:" + DATAONE_SHA, safe="")
ARCHIVE = "https://dataverse.harvard.edu/api/access/datafile/7122075"
ARCHIVE_BYTES = 1_496_320_799
DELIVERY = "dvn-cloud-iqss.s3.amazonaws.com"
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
MAGIC = b"Rar!\x1a\x07\x01\x00"
PRODUCT = re.compile(
    r"S1[A-D]_(?:IW|EW|S[1-6]|WV)_(?:GRD[HMF]|RAW_|SLC_)_[0-2]S[A-Z]{2}_"
    r"\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[A-F0-9]{6}_[A-F0-9]{4}", re.I)
TIME = re.compile(r"(?<!\d)20\d{6}[tT_-]?\d{6}(?!\d)")
METADATA_TYPES = {".csv", ".geojson", ".gpkg", ".json", ".md", ".safe", ".tif",
                  ".tiff", ".xml", ".xlsx", ".yaml", ".yml"}


class PublicArchive:
    def __init__(self):
        self.session = requests.Session()
        self.session.auth = lambda request: request
        self.session.headers["Accept-Encoding"] = "identity"
        self.target = None
        self.proofs = []
        self.byte_count = 0

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.session.close()

    def discover(self):
        with self.session.get(DATAONE, stream=True, timeout=(7, 12)) as response:
            data = response.raw.read(16_385, decode_content=True)
            response.raise_for_status()
        if len(data) > 16_384 or sha256(data).hexdigest() != DATAONE_SHA:
            raise ValueError("DataONE immutable schema.org metadata digest mismatch")
        meta = json.loads(data)
        expected = [item for item in meta["distribution"] if item["contentSize"] == ARCHIVE_BYTES]
        if meta["@id"] != DOI or len(expected) != 1 or expected[0]["contentUrl"] != ARCHIVE:
            raise ValueError("DataONE does not advertise exactly the expected Harvard file")
        return {"url": DATAONE, "bytes": len(data), "sha256": DATAONE_SHA, "status": 200,
                "name": expected[0]["name"], "source": ARCHIVE, "license": meta["license"]}

    def read(self, start, count):
        stop = start + count - 1
        if start < 0 or count < 1 or stop >= ARCHIVE_BYTES or self.byte_count + count > MAX_ARCHIVE_BYTES:
            raise ValueError("Request exceeds verified archive range or 8 MiB transfer budget")
        headers = {"Range": f"bytes={start}-{stop}"}
        if self.target is None:
            with self.session.get(ARCHIVE, headers=headers, allow_redirects=False, stream=True,
                                  timeout=(7, 15)) as response:
                target = response.headers.get("Location", "")
                host = urlsplit(target)
                if response.status_code != 303 or host.scheme != "https" or host.hostname != DELIVERY:
                    raise ValueError(f"Harvard did not return the expected public archive redirect ({response.status_code})")
                self.target = target
        with self.session.get(self.target, headers=headers, allow_redirects=False, stream=True,
                              timeout=(7, 18)) as response:
            expected = f"bytes {start}-{stop}/{ARCHIVE_BYTES}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError(f"Archive delivery did not honor public byte range ({response.status_code})")
            data = response.raw.read(count, decode_content=True)
        if len(data) != count:
            raise ValueError("Archive byte range was truncated")
        self.byte_count += len(data)
        self.proofs.append({"status": 206, "host": DELIVERY, "content_range": expected,
                            "bytes": count, "sha256": sha256(data).hexdigest()})
        return data


def vint(data, index):
    value = 0
    for shift in range(0, 70, 7):
        current = data[index]
        value |= (current & 0x7f) << shift
        index += 1
        if current < 128:
            return value, index
    raise ValueError("Invalid RAR5 vint")


def frame(data, index):
    expected_crc = int.from_bytes(data[index:index + 4], "little")
    size, payload = vint(data, index + 4)
    end = payload + size
    if end > len(data) or size > 2_097_151:
        raise ValueError("RAR5 header exceeds fetched data")
    if crc32(data[index + 4:end]) != expected_crc:
        raise ValueError("RAR5 header CRC does not agree")
    return payload, end


def block(data, index):
    begin, end = frame(data, index)
    kind, pos = vint(data, begin)
    flags, pos = vint(data, pos)
    extra, packed = 0, 0
    if flags & 1:
        extra, pos = vint(data, pos)
    if flags & 2:
        packed, pos = vint(data, pos)
    detail = {"type": kind, "packed": packed, "end": end, "extra": extra, "pos": pos}
    if kind in (2, 3):
        file_flags, pos = vint(data, pos)
        _, pos = vint(data, pos)
        _, pos = vint(data, pos)
        pos += 4 * int(bool(file_flags & 2)) + 4 * int(bool(file_flags & 4))
        compression, pos = vint(data, pos)
        _, pos = vint(data, pos)
        length, pos = vint(data, pos)
        if pos + length > end - extra:
            raise ValueError("RAR5 member name extends past its header")
        detail.update(name=data[pos:pos + length].decode("utf-8"),
                      directory=bool(file_flags & 1), compression=(compression >> 7) & 7)
    return detail


def main_locator(data):
    if data[:8] != MAGIC:
        raise ValueError("Unexpected RAR5 signature")
    main = block(data, 8)
    if main["type"] != 1:
        raise ValueError("RAR5 has no documented main archive block")
    flags, _ = vint(data, main["pos"])
    if flags & 1:
        raise ValueError("Multi-volume archive is outside this fixed metadata screen")
    pos = main["end"] - main["extra"]
    while pos < main["end"]:
        size, begin = vint(data, pos)
        kind, field = vint(data, begin)
        if kind == 1:
            locator_flags, field = vint(data, field)
            if locator_flags & 1:
                offset, _ = vint(data, field)
                if offset > 0:
                    return 8 + offset
        pos = begin + size
    raise ValueError("Archive has no RAR5 Quick Open locator")


def inspect_cache(payload, quick_at):
    pos = 0
    members = []
    record_count = 0
    types = Counter()
    last = -1
    while pos < len(payload):
        start, end = frame(payload, pos)
        flags, cursor = vint(payload, start)
        distance, cursor = vint(payload, cursor)
        size, cursor = vint(payload, cursor)
        member_at = quick_at - distance
        if flags or cursor + size != end or not (last < member_at < quick_at):
            raise ValueError("Unexpected Quick Open record flags, size or original offset")
        header = block(payload[cursor:end], 0)
        if header["end"] != size:
            raise ValueError("Cached record is not exactly one full header")
        types[header["type"]] += 1
        if header["type"] == 2:
            members.append((member_at, header))
        last = member_at
        pos = end
        record_count += 1
    return record_count, types, members


def inspect_gap(archive, start, stop):
    data = archive.read(start, stop - start)
    pos = 0
    members = []
    while pos < len(data):
        header = block(data, pos)
        if header["type"] not in (2, 3):
            raise ValueError("Unrecognized block in a gap between original file headers")
        packed_end = header["end"] + header["packed"]
        if packed_end > len(data):
            raise ValueError("Uncached member overran its exact gap interval")
        members.append((start + pos, header))
        pos = packed_end
    return members


def enumerate_members(archive, main, cached, quick_at):
    ranges = []
    previous_end = main["end"] + main["packed"]
    for offset, header in cached:
        if previous_end > offset:
            raise ValueError("Quick Open original archive offsets overlap")
        if previous_end < offset:
            ranges.append((previous_end, offset))
        previous_end = offset + header["end"] + header["packed"]
    if previous_end < quick_at:
        ranges.append((previous_end, quick_at))
    uncached = [member for start, stop in ranges for member in inspect_gap(archive, start, stop)]
    if quick_at <= previous_end:
        raise ValueError("Expected label/metadata section before the Quick Open index")
    return sorted([*cached, *uncached]), ranges, uncached


def inspect_member_names(members, source_cache):
    files = [member["name"] for _, member in members if member["type"] == 2 and not member["directory"]]
    if len(set(files)) != len(files):
        raise ValueError("RAR5 cache names contain ambiguous duplicate paths")
    suffixes = Counter(Path(name).suffix.lower() for name in files)
    sensor_source_ids = defaultdict(set)
    split_counts = Counter()
    for name in files:
        _, kind, part, base = name.split("/")
        split_counts[f"{kind}/{part}"] += 1
        series = re.fullmatch(r"([A-Za-z]+)_(\d+)_(\d+)_(\d+)\.(jpg|txt)", base)
        if series:
            sensor, opaque_scene, *_ = series.groups()
            sensor_source_ids[sensor].add(opaque_scene)
    image_paths = {name for name in files if name.lower().endswith(".jpg")}
    label_paths = {name.replace("/labels/", "/images/").removesuffix(".txt") + ".jpg"
                   for name in files if "/labels/" in name and name.lower().endswith(".txt")}
    products = sorted({match.upper() for name in files for match in PRODUCT.findall(name)})
    registry = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))
    source = registry["registry"](source_cache)
    matches = registry["compare_products"](products, source) if products else None
    return {"regular_files": len(files), "suffix_counts": dict(suffixes),
            "split_file_counts": dict(split_counts),
            "image_excess_without_matching_label_path": len(image_paths - label_paths),
            "label_excess_without_matching_image_path": len(label_paths - image_paths),
            "opaque_image_and_label_series_counts": {key: len(value) for key, value in sensor_source_ids.items()},
            "sentinel_1_opaque_series": sorted(sensor_source_ids.get("Sen", ())),
            "sentinel_name_examples_by_split": {
                part: [name for name in files if f"/images/{part}/Sen_" in name][:3]
                for part in ("train", "val", "test")
            },
            "provenance_document_paths": [name for name in files if Path(name).suffix.lower() in METADATA_TYPES],
            "non_label_text_paths": [name for name in files if name.lower().endswith(".txt")
                                     and "/labels/" not in name.lower()],
            "path_names_with_precise_time": sum(bool(TIME.search(name)) for name in files),
            "sentinel_1_product_ids": products, "rfinject_matching_acquisitions": matches,
            "rfinject_verified_registry_count": len(source)}


def run(cache):
    with PublicArchive() as archive:
        provider = archive.discover()
        prefix = archive.read(0, 256)
        quick_at = main_locator(prefix)
        quick = block(archive.read(quick_at, 256), 0)
        if quick["type"] != 3 or quick["name"] != "QO" or quick["compression"] != 0:
            raise ValueError("Main locator did not identify an uncompressed Quick Open index")
        index_begin = quick_at + quick["end"]
        index = archive.read(index_begin, quick["packed"])
        count, types, cached = inspect_cache(index, quick_at)
        members, gaps, uncached = enumerate_members(archive, block(prefix, 8), cached, quick_at)
        names = inspect_member_names(members, cache)
        return {"provider_metadata": provider, "archive_total_bytes": ARCHIVE_BYTES,
                "archive_transfer_bytes": archive.byte_count, "reader_range_proofs": archive.proofs,
                "quick_open_block_offset": quick_at, "quick_open_payload_bytes": len(index),
                "quick_open_records": count, "quick_open_header_types": dict(types),
                "exact_gaps_checked": len(gaps), "uncached_block_types": dict(Counter(
                    header["type"] for _, header in uncached)),
                "uncached_directory_count": sum(header.get("directory", False) for _, header in uncached),
                **names,
                "new_scoring_vessels": 0, "new_scoring_area_km2": 0}


def jpeg_markers(data):
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Stored JPEG lacks image magic")
    at = 2
    markers = []
    while at < len(data) - 3:
        if data[at] != 255:
            raise ValueError("Unexpected JPEG marker origin")
        marker = data[at + 1]
        if marker == 0xDA:
            return markers, True
        length = int.from_bytes(data[at + 2:at + 4], "big")
        if length < 2:
            raise ValueError("Invalid JPEG segment length")
        stop = at + 2 + length
        if stop > len(data):
            break
        markers.append((marker, data[at + 4:stop]))
        at = stop
    return markers, False


def inspect_one_tile(target, choice):
    offset, item = choice
    with PublicArchive() as archive:
        archive.target = target
        original = archive.read(offset, item["end"])
        if block(original, 0) != item:
            raise ValueError("Original sampled tile header disagrees with cached metadata")
        data = archive.read(offset + item["end"], min(4_096, item["packed"]))
        markers, complete = jpeg_markers(data)
        apps = [tag for marker, tag in markers if 0xE1 <= marker <= 0xEF or marker == 0xFE]
        types = [f"0x{marker:02x}" for marker, tag in markers
                 if marker == 0xFE or 0xE0 <= marker <= 0xEF]
        suspected = [identifier.upper() for tag in apps
                     for identifier in PRODUCT.findall(tag.decode("ascii", errors="ignore"))]
        return {"full_marker_header": complete, "metadata_marker_types": types,
                "sentinel_1_product_ids": suspected, "range_proofs": archive.proofs}


def sample_stored_jpegs():
    with PublicArchive() as archive:
        # The registered stage 1 receipt established these fixed offsets.
        quick_at = 1_495_309_673
        index_at = 1_495_309_694
        index_end = 1_496_320_791
        index = archive.read(index_at, index_end - index_at)
        if sha256(index).hexdigest() != "417eb6f38efde6a570c584efac6359bbf86df48b821ea4020b3f664c8ab264b7":
            raise ValueError("Quick Open index SHA-256 disagrees with stage 1 receipt")
        _, _, members = inspect_cache(index, quick_at)
        chosen = {}
        for offset, item in members:
            name = Path(item["name"]).name
            if not name.startswith("Sen_") or item["compression"] != 0:
                continue
            code = name.split("_")[1]
            if code not in chosen:
                chosen[code] = (offset, item)
        if len(chosen) != 34:
            raise ValueError("Stage 1 identified 34 Sentinel series with stored JPEGs")
        with ThreadPoolExecutor(max_workers=5) as workers:
            results = dict(zip(chosen, workers.map(
                lambda choice: inspect_one_tile(archive.target, choice), chosen.values())))
        total = archive.byte_count + sum(entry["bytes"] for row in results.values()
                                         for entry in row["range_proofs"])
        return {"checked_series_count": len(chosen), "scope": "one stored JPEG per available Sentinel code",
                "archive_transfer_bytes": total, "index_proof": archive.proofs, "samples": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_raw_catalogue", type=Path)
    parser.add_argument("--sample-stored-jpegs", action="store_true")
    args = parser.parse_args()
    result = sample_stored_jpegs() if args.sample_stored_jpegs else run(args.ordinary_raw_catalogue)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
