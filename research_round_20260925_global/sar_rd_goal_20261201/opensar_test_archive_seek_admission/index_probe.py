
"""Bounded range inspection for standard zstd seek tables and public test manifests."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import requests


REVISION = "e90a0c0465cfb8484b4f356ef968d976054f453a"
OWNER_DATASET = "opensar-insight/vessel-detection-dataset"
RESOLVED = f"https://huggingface.co/datasets/{OWNER_DATASET}/resolve/{REVISION}/test/"
TREE = f"https://huggingface.co/api/datasets/{OWNER_DATASET}/tree/{REVISION}"
RELEASES = "https://api.github.com/repos/ESA-PhiLab/OpenSARInsight/releases?per_page=20"
ARCHIVES = {
    "range_compressed_rescaled": 4_226_758_338,
    "raw": 7_181_327_816,
    "labels": 222_414,
}
SLICE_LENGTH = 256 * 1024
FRAME_MAGIC = b"\x28\xb5\x2f\xfd"
SEEKABLE_MAGIC = b"\xb1\xea\x92\x8f"


def range_tasks():
    dataset = f"{RESOLVED}test_range_compressed_rescaled.tar.zst"
    out = {"rc_head": (dataset, 0, SLICE_LENGTH, ARCHIVES["range_compressed_rescaled"])}
    for key, filename in (("rc_tail", "range_compressed_rescaled"), ("raw_tail", "raw"), ("xml_tail", "labels")):
        length = 1024 if filename == "labels" else SLICE_LENGTH
        total = ARCHIVES[filename]
        out[key] = (f"{RESOLVED}test_{filename}.tar.zst", total - length, length, total)
    for position in range(1, 8):
        total = ARCHIVES["range_compressed_rescaled"]
        out[f"rc_{position}_eighths"] = (dataset, total * position // 8, SLICE_LENGTH, total)
    return out


def range_read(item):
    key, (url, start, length, total) = item
    last = start + length - 1
    headers = {"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, stream=True, timeout=(6, 15), auth=lambda r: r) as response:
        proof = response.headers.get("Content-Range")
        body = response.raw.read(length + 1, decode_content=True)
        if response.status_code != 206 or proof != f"bytes {start}-{last}/{total}" or len(body) != length:
            raise ValueError("Range request did not read expected scientific archive interval")
    return key, dict(http=206, url=url, bytes=length, range=proof, sha256=sha256(body).hexdigest(),
                     zstd_frame_magic_count=body.count(FRAME_MAGIC),
                     zstd_standard_seekable_footer=body.endswith(SEEKABLE_MAGIC),
                     plaintext_rc_member_suffix_count=body.count(b"rescaled.npy"))


def metadata_read(entry):
    key, url = entry
    with requests.get(url, stream=True, timeout=(6, 15), auth=lambda r: r) as response:
        response.raise_for_status()
        payload = response.raw.read(32_001, decode_content=True)
        if len(payload) > 32_000 or response.headers.get("Link"):
            raise ValueError("Unprocessed catalogue bytes or pagination")
    body = json.loads(payload)
    rows = [r["path"] for r in body] if key.startswith("tree") else len(body)
    return key, {"http": 200, "url": url, "response_bytes": len(payload), "listed": rows}


def run():
    with ThreadPoolExecutor(6) as pool:
        spans = dict(pool.map(range_read, range_tasks().items()))
        catalogues = dict(pool.map(metadata_read, {
            "tree_root": TREE, "tree_test": TREE + "/test?recursive=true", "github_releases": RELEASES,
        }.items()))
    return {"bounded_range_reads": spans, "catalogues": catalogues,
            "range_read_bytes_total": sum(v["bytes"] for v in spans.values())}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

