"""Recover public SLC counterparts for independently indexed RC/XML bag training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import tifffile
import zstandard
from acquire_positive import CachedStream, PublicSession, annotations, write_atomic


def collect(split, root, labels_root, vessel_flag):
    out = root / split
    out.mkdir(parents=True, exist_ok=True)
    with PublicSession() as session:
        packed = (labels_root / f"{split}_labels.tar.zst").read_bytes()
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(packed)) as handle, tarfile.open(fileobj=handle, mode="r|") as tar:
            labels = annotations(tar, vessel_flag=vessel_flag)
        stream = CachedStream(split, root, "patches", session)
        matched = []
        with zstandard.ZstdDecompressor().stream_reader(stream, closefd=False) as handle, tarfile.open(fileobj=handle, mode="r|") as tar:
            for member in tar:
                name = Path(member.name).name
                key = re.fullmatch(r"DB_OPENSAR_VD_(\d+)_SLC_VH\.tiff?", name, re.I)
                if not key or (vessel_flag != "all" and key[1] not in labels) or not member.isfile():
                    continue
                if not 0 < member.size < 4_000_000:
                    raise ValueError("Unexpected SLC payload size.")
                data = tar.extractfile(member).read()
                slc = tifffile.imread(io.BytesIO(data))
                if slc.ndim != 2 or not np.iscomplexobj(slc) or not np.isfinite(slc).all():
                    raise ValueError("Unexpected SLC format " + name)
                write_atomic(out / name, data)
                matched.append(int(key[1]))
                if len(matched) % 10 == 1:
                    print(split, "eligible SLCs", len(matched), "last", key[1], flush=True)
                if vessel_flag != "all" and len(matched) == len(labels):
                    break
        summary = {"split": split, "eligible_slcs": len(matched), "label_candidates": len(labels),
                   "compressed_prefix_bytes": stream.offset, "patch_ids": sorted(matched)}
        write_atomic(root / f"{split}_{vessel_flag}_slc_manifest.json", json.dumps(summary).encode())
        print(split, "completed", len(matched), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--labels", type=Path, required=True)
    cli.add_argument("--splits", nargs="+", choices=["train", "val","test"], default=["train","val"])
    cli.add_argument("--vessel-flag", choices=["true","false","all"], default="true")
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=len(args.splits)) as pool:
        for task in [pool.submit(collect, split, args.root, args.labels, args.vessel_flag) for split in args.splits]:
            task.result()
