"""Read public RFInject object listings only and bound clean echo retrieval."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from math import ceil
from pathlib import Path

from rfinject_timing import ASSETS, BASE, GROUPS, get

API = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"


def measure(day, index):
    path = f"{ASSETS[day]}/burst_{index}/echo"
    header, _ = get(BASE + path + "/zarr.json")
    echo = json.loads(header)
    shape = echo["shape"]
    chunks = echo["chunk_grid"]["configuration"]["chunk_shape"]
    if len(shape) != 2 or echo["data_type"] != "complex64":
        raise ValueError("Unexpected clean echo schema")
    expected = set(product(*(range(ceil(n / c)) for n, c in zip(shape, chunks, strict=True))))
    listing, _ = get(API + path + "/c?recursive=true&limit=200", max_full_bytes=128 << 10)
    records = json.loads(listing)
    objects = {}
    for x in records:
        first, second = x["path"].removeprefix(path + "/c/").split("/")
        location = int(first), int(second)
        if location in objects or x["type"] != "file" or x["size"] <= 0:
            raise ValueError("Invalid or repeated clean echo chunk entry")
        objects[location] = x["size"]
    if set(objects) != expected:
        raise ValueError("Incomplete listing or incompatible chunk grid")
    lo = (shape[0] - 64) // 2
    hi = lo + 64
    time_chunks = set(range(lo // chunks[0], (hi - 1) // chunks[0] + 1))
    central = [size for (t, _), size in objects.items() if t in time_chunks]
    return {
        "index": index, "echo_shape": shape, "chunks_shape": chunks, "all_chunk_objects": len(objects),
        "all_echo_chunk_compressed_bytes": sum(objects.values()),
        "all_echo_uncompressed_bytes": 8 * shape[0] * shape[1],
        "central_64_rows_start_inclusive_stop_exclusive": [lo, hi],
        "central_64_azimuth_chunk_indices": sorted(time_chunks),
        "central_64_full_fast_time_chunk_objects": len(central),
        "central_64_full_fast_time_compressed_bytes": sum(central),
        "metadata_bytes_received": len(header) + len(listing),
    }


def run():
    requested = [(day, index) for day, groups in GROUPS.items() for index in groups]
    with ThreadPoolExecutor(max_workers=5) as pool:
        data = list(pool.map(lambda key: measure(*key), requested))
    by_day = {day: [item for (d, _), item in zip(requested, data, strict=True) if d == day]
              for day in GROUPS}
    return dict(
        source="ESA-philab/RFInject-v1-L0 clean echo public bucket listings",
        raw_signal_bytes_read=0, ais_data_read=False, formal_confirmation_scored=False,
        days={day: dict(
            groups=groups,
            totals={k: sum(row[k] for row in groups) for k in
                    ("all_echo_chunk_compressed_bytes", "all_echo_uncompressed_bytes",
                     "central_64_full_fast_time_compressed_bytes", "metadata_bytes_received")})
              for day, groups in by_day.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("echo_inventory.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
