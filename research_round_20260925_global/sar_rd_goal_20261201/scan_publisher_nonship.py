"""Extract matched public nonship RC candidates from the independently acquired cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import zstandard

from acquire_positive import CHUNK, REVISION, annotations, write_atomic


class Snapshot:
    def __init__(self, root):
        self.root = root
        self.total = int((root / "length.txt").read_text())
        self.limit = 0
        for idx in range((self.total + CHUNK - 1) // CHUNK):
            p = root / f"{idx:05d}.bin"
            expected = min(self.total - self.limit, CHUNK)
            if not p.exists() or p.stat().st_size != expected:
                break
            self.limit += expected
        self.offset = 0
        self.idx = -1
        self.data = b""

    def read(self, n):
        if self.offset >= self.limit:
            return b""
        idx, pos = divmod(self.offset, CHUNK)
        if idx != self.idx:
            self.data = (self.root / f"{idx:05d}.bin").read_bytes()
            self.idx = idx
        part = self.data[pos:pos+n]
        self.offset += len(part)
        return part


def scan(split, intake, train_stop_id=None, cache_root=None):
    cache = (cache_root or intake) / "range_cache" / split
    destination = intake / "publisher_nonship" / split
    destination.mkdir(parents=True, exist_ok=True)
    with zstandard.ZstdDecompressor().stream_reader(Snapshot(cache / "labels"),closefd=False) as stream, tarfile.open(fileobj=stream, mode="r|") as tf:
        eligible = annotations(tf, "false")
    snapshot = Snapshot(cache / "range_compressed_rescaled")
    found = []
    reached_stop = False
    vh_ids = set()
    vh_headers = 0
    try:
        with zstandard.ZstdDecompressor().stream_reader(snapshot,closefd=False) as stream, tarfile.open(fileobj=stream, mode="r|") as tf:
            for m in tf:
                if reached_stop:
                    break
                name = Path(m.name).name
                match = re.search(r"-VD_(\d+)_rescaled\.npy$",name)
                if not (match and "-vh-" in name and m.isfile() and 0 < m.size < 16_000_000):
                    continue
                idx = match[1]
                vh_ids.add(idx)
                vh_headers += 1
                reached_stop = split == "train" and idx == str(train_stop_id)
                if idx not in eligible:
                    continue
                xmlname, xml, boxes, scene = eligible[idx]
                raw = tf.extractfile(m).read()
                arr = np.load(io.BytesIO(raw),allow_pickle=False)
                if arr.ndim != 2 or not np.iscomplexobj(arr) or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid RC input {split} {idx}")
                count = sum(b[2] <= arr.shape[0] and b[3] <= arr.shape[1] for b in boxes)
                if not count:
                    continue
                if not (destination/name).is_file():
                    write_atomic(destination/name,raw)
                if not (destination/xmlname).is_file():
                    write_atomic(destination/xmlname,xml)
                found.append({"id":int(idx),"scene":scene,"high_false_in_bounds":count,"shape":list(arr.shape),"rc_sha256":hashlib.sha256(raw).hexdigest(),"xml_sha256":hashlib.sha256(xml).hexdigest()})
    except (tarfile.ReadError,EOFError,zstandard.ZstdError):
        if snapshot.limit == snapshot.total:
            raise
    summary = {"revision":REVISION,"split":split,"publisher_flag":"false", "requested_train_stop_id":train_stop_id if split=="train" else None,"stop_id_reached":reached_stop,"available_prefix":snapshot.limit,"total_bytes":snapshot.total,
               "eligible_xml":len(eligible),"unique_vh_ids_encountered":len(vh_ids),"vh_headers_encountered":vh_headers,"accepted":found}
    write_atomic(destination.parent / f"{split}_admission.json", (json.dumps(summary,indent=2)+"\n").encode())
    print(split, snapshot.limit, "available compressed bytes", len(found),"publisher-negative patches",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("intake",type=Path)
    cli.add_argument("--splits",nargs="+",choices=("train","val","test"),default=["train","val","test"])
    cli.add_argument("--train-stop-id",type=int)
    cli.add_argument("--cache-root",type=Path,default=None)
    args=cli.parse_args()
    with ThreadPoolExecutor(len(args.splits)) as pool:
        list(pool.map(lambda split: scan(split,args.intake,args.train_stop_id,args.cache_root),args.splits))