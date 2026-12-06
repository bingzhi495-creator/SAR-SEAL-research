"""Bounded exact-ID tests for official SARFish and OSSDD public archives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import RawIOBase, StringIO
import json
from pathlib import Path
import re
import runpy
from zipfile import ZipFile

import requests

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "sarfish_holdout_honduras_reference"
OSH = "https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset/resolve/main/ossdd.zip"
OSS_LEN = 14_407_760_414
ORIGINAL_XVIEW = "https://iuu.xview.us/download-links"


class Ranges(RawIOBase):
    def __init__(self):
        self.position = 0
        self.bytes_read = 0
        self.proofs = []

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, origin=0):
        self.position = (0, self.position, OSS_LEN)[origin] + offset
        return self.position

    def read(self, count=-1):
        cap = OSS_LEN - self.position
        count = cap if count < 0 else min(count, cap)
        if not count:
            return b""
        if count > 8_000_000 or self.bytes_read + count > 9_000_000:
            raise ValueError("Archive metadata byte cap exceeded")
        low = self.position
        high = low + count - 1
        headers = {"Range": f"bytes={low}-{high}", "Accept-Encoding": "identity"}
        with requests.get(OSH, params={"osdd_index": f"{low}-{high}"}, headers=headers,
                          auth=lambda request: request, timeout=(8, 30), stream=True) as response:
            interval = response.headers.get("Content-Range")
            if response.status_code != 206 or interval != f"bytes {low}-{high}/{OSS_LEN}":
                raise ValueError(f"Publisher did not honor metadata range ({response.status_code})")
            body = response.raw.read(count + 1)
        if len(body) != count:
            raise ValueError("Archive metadata range incomplete")
        self.proofs.append(dict(content_range=interval, bytes=count, sha256=sha256(body).hexdigest()))
        self.position += count
        self.bytes_read += count
        return body


def inspect_ossdd():
    wire = Ranges()
    with ZipFile(wire) as archive:
        names = archive.namelist()
        manifest = archive.getinfo("metadata.csv")
        if manifest.file_size > 1_500_000 or manifest.compress_size > 160_000:
            raise ValueError("Original metadata sheet exceeds fixed bounds")
        data = archive.read(manifest)
        table = csv.DictReader(StringIO(data.decode("utf-8-sig")))
        rows = list(table)
    files = {row["file_name"] for row in rows}
    identities = {name.split("_", 1)[0] for name in files}
    return dict(archive_source=OSH, raw_transfer_bytes=wire.bytes_read, range_receipts=wire.proofs,
                directory_entries=len(names), metadata_columns=table.fieldnames,
                metadata_rows=len(rows), metadata_sha256=sha256(data).hexdigest(),
                opaque_prefixes=len(identities), split_counts=dict(Counter(row["split"] for row in rows)),
                labels_with_native_indicator_in_name=sum(bool(re.search(
                    r"S1[A-D]_IW_(RAW|GRD|SLC)|20\d{6}T\d{6}", s, flags=re.IGNORECASE)) for s in names),
                explicit_source_id_or_time_metadata=any(
                    re.search(r"source|product|time|date", x, flags=re.IGNORECASE) for x in table.fieldnames))


def inspect_sarfish(cache):
    baseline = runpy.run_path(str(PRIOR / "probe.py"))
    body, proof = baseline["public"](baseline["AUTHOR_MAP"], 1_100_000)
    declarations = list(csv.DictReader(StringIO(body.decode("utf-8-sig"))))
    raw = baseline["registry"](cache)
    parts = {}
    for split, total in sorted(Counter(row["DATA_PARTITION"] for row in declarations).items()):
        parts[split] = dict(scene_count=total)
        for kind in ("GRD", "SLC"):
            names = {row[kind + "_product_identifier"].removesuffix(".SAFE") for row in declarations
                     if row["DATA_PARTITION"] == split}
            if len(names) != total:
                raise ValueError("Duplicate focused product within original mapping split")
            parts[split][kind] = baseline["compare_products"](names, raw)
    return dict(partitions=parts, total_correspondence_rows=len(declarations),
                raw_registry_count=len(raw), manifest=proof)


def inspect_xview():
    with requests.get(ORIGINAL_XVIEW, timeout=(7, 14), auth=lambda request: request, stream=True) as response:
        body = response.raw.read(8_001)
        if len(body) > 8_000:
            raise ValueError("xView landing page exceeded fixed cap")
        return dict(url=ORIGINAL_XVIEW, status=response.status_code,
                    response_bytes=len(body), response_sha256=sha256(body).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_raw_catalog", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(3) as pool:
        future = (pool.submit(inspect_sarfish, args.ordinary_raw_catalog),
                  pool.submit(inspect_ossdd), pool.submit(inspect_xview))
        parts, ossdd, xview = [task.result() for task in future]
    result = dict(SARFish=parts, OSSDD=ossdd, xView3_historical_landing=xview,
                  formally_scored=False, verified_ship_count=0, verified_water_area_km2=0)
    (HERE / "admission.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(dict(SARFish=parts["partitions"], OSSDD_total_entries=ossdd["directory_entries"],
               xView_landing_status=xview["status"]))
