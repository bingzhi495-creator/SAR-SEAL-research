"""Pair OSSDD chip aliases with original public OpenSARShip products without downloading chips."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import re
from struct import unpack_from
from zipfile import ZipFile
import zlib

from probe import PublicZip, payload_start


ORIGINAL = "https://opensar.sjtu.edu.cn/openSAR/OpenSARShip_1.zip"
OSSDD = "https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset/resolve/46cee3d/ossdd.zip"
PRODUCT = re.compile(r"(S1[AB])_(IW)_(?:GRDH|SLC_)_(1S[A-Z]{2})_"
                     r"(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_([0-9A-F]{4})")
NATIVE = re.compile(r"(s1[abcd])-(iw)-raw-s-[a-z]{2}-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})\.zarr")
METADATA_OFF = 14_400_448_337
METADATA_PACKED = 143_728
METADATA_BYTES = 1_431_254
METADATA_CRC = 0x4F602607


def original_parents():
    archive = PublicZip(ORIGINAL)
    with ZipFile(archive) as source:
        members = source.infolist()
        ids = {match.group(0): match.groups() for item in members
               for match in PRODUCT.finditer(item.filename)}
    if len(ids) != 41 or len({parts[-1] for parts in ids.values()}) != 41:
        raise ValueError("Original v1 metadata did not identify 41 unique acquisitions and aliases")
    return ids, {"publisher_url": ORIGINAL, "archive_bytes": archive.size, "range_bytes": archive.network_bytes,
                 "zip_member_count": len(members), "ranges": archive.receipts}


def ossdd_metadata():
    archive = PublicZip(OSSDD)
    # Recheck the reported member in the ZIP central directory's tail without
    # requesting the 7 MiB whole central directory or any other member contents.
    tail = archive.range(archive.size-(64 << 10), 64 << 10)
    at = tail.index(b'metadata.csv')
    if tail[at-46:at-42] != b'PK\x01\x02':
        raise ValueError("The metadata name was not found in its central directory entry")
    crc, compressed, expanded = unpack_from('<3I', tail, at-30)
    extra_id, extra_size, offset = unpack_from('<HHQ', tail, at+len('metadata.csv'))
    if (crc, compressed, expanded, extra_id, extra_size, offset) != (
            METADATA_CRC, METADATA_PACKED, METADATA_BYTES, 1, 8, METADATA_OFF):
        raise ValueError("OSSDD ZIP64 metadata directory identity disagrees with the expected version")
    from zipfile import ZipInfo
    info = ZipInfo('metadata.csv')
    info.header_offset = offset
    raw = archive.range(payload_start(archive, info), METADATA_PACKED)
    data = zlib.decompress(raw, -15)
    if len(data) != METADATA_BYTES or zlib.crc32(data) != METADATA_CRC:
        raise ValueError("OSSDD metadata CRC or size disagrees with the central directory")
    return list(csv.DictReader(StringIO(data.decode('utf-8-sig')))), {
        "publisher_url": OSSDD, "archive_bytes": archive.size, "csv_sha256": sha256(data).hexdigest(),
        "csv_crc32": f"{crc:08x}", "csv_packed_bytes": compressed, "csv_bytes": expanded,
        "range_bytes": archive.network_bytes, "ranges": archive.receipts}


def main(names, project_registry, output):
    with ThreadPoolExecutor(max_workers=2) as pool:
        original = pool.submit(original_parents)
        ossdd = pool.submit(ossdd_metadata)
        ids, parent_proof = original.result()
        rows, ossdd_proof = ossdd.result()
    alias_to_id = {parts[-1].lower(): name for name, parts in ids.items()}
    chip_to_split = defaultdict(set)
    aliases = defaultdict(set)
    for row in rows:
        name = row['file_name']
        alias, sample = name.split('_', 1)
        if not re.fullmatch(r'[0-9a-f]{4}', alias) or not re.fullmatch(r'\d+(?:_\d+)*\.tif', sample):
            raise ValueError("The author changed the chip-name format")
        split = row['split']
        aliases[alias].add(split)
        chip_to_split[name].add(split)
    mapped = set(alias_to_id).intersection(aliases)
    native = [x.groups() for name in json.loads(names.read_bytes()) if (x := NATIVE.fullmatch(name))]
    native_unique = set(native)
    matches = [name for name, (sat, mode, _, ts, te, orbit, take, _) in ids.items()
               if any(sat.lower() == p and mode.lower() == m and (orbit, take.lower()) == (o, d)
                      and ts.lower() <= e and te.lower() >= s for p, m, s, e, o, d in native_unique)]
    counts = Counter(row['split'] for row in rows)
    split_sources = {split: sum(split in values for values in aliases.values()) for split in sorted(counts)}
    overlap = sorted(alias for alias, values in aliases.items() if len(values) > 1)
    split_pairs = {}
    for a, b in combinations(sorted(counts), 2):
        split_pairs[f'{a}_and_{b}'] = sorted(alias for alias, values in aliases.items() if {a, b} <= values)
    published = json.loads(project_registry.read_bytes())
    selected = published['source_product_registry']
    if any(alias not in mapped or not selected[alias]['exact_original_at_copernicus'] for alias in overlap):
        raise ValueError("Independent Copernicus product corroboration failed for the shared aliases")
    actual_scope = {
        "published_registry_sha256": sha256(project_registry.read_bytes()).hexdigest(),
        "selected_project_source_parents": sum(row['in_source_protocol'] for row in selected.values()),
        "shared_author_aliases_in_project_selected_source": sum(selected[alias]['in_source_protocol'] for alias in overlap),
        "project_source_train_vs_source_holdout": published['source_train_vs_source_date_holdout'],
    }
    result = {"original_parent_source": parent_proof, "ossdd_metadata_source": ossdd_proof,
              "metadata_columns": list(rows[0]), "metadata_rows": len(rows), "chip_counts_by_split": dict(counts),
              "distinct_parent_ids": len(ids), "prefix_counts_by_split": split_sources,
              "distinct_metadata_prefixes": len(aliases), "metadata_prefixes_matching_one_source_parent": len(mapped),
              "unmapped_metadata_prefixes": sorted(set(aliases)-mapped),
              "original_prefixes_not_in_metadata": sorted(set(alias_to_id)-mapped),
              "cross_split_product_suffixes": overlap, "prefixes_by_pair_of_splits": split_pairs,
              "project_selected_source_overlap_check": actual_scope,
              "cross_split_full_chip_filenames": sum(len(splits)>1 for splits in chip_to_split.values()),
              "parent_first_utc": min(parts[3] for parts in ids.values()),
              "parent_last_utc": max(parts[4] for parts in ids.values()),
              "parent_products_by_type": dict(Counter(name[7:11] for name in ids)),
              "ordinary_rf_inject_parent_count": len(native_unique),
              "ordinary_rf_inject_first_utc": min(row[2] for row in native_unique),
              "ordinary_rf_inject_exact_same_pass_count": len(matches), "chip_pixels_read": False,
              "training_or_scoring_executed": False}
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('rf_inject_names', type=Path)
    parser.add_argument('project_source_registry', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.rf_inject_names, args.project_source_registry, args.output)
