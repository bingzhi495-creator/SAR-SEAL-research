"""Verify each contiguous full public archive against the publisher's pinned Git LFS object."""
import argparse
import hashlib
import json
from pathlib import Path

from acquire_positive import CHUNK, PublicSession, REVISION


def verify(split, root):
    with PublicSession() as session:
        url = f"https://huggingface.co/api/datasets/opensar-insight/vessel-detection-dataset/tree/{REVISION}/{split}"
        response = session.get(url, timeout=(10, 25))
        response.raise_for_status()
        listing = {Path(item["path"]).name: item for item in response.json() if "lfs" in item}
    rows = []
    for kind in ("labels", "range_compressed_rescaled"):
        archive = f"{split}_{kind}.tar.zst"
        lfs = listing[archive]["lfs"]
        total = lfs["size"]
        folder = root / "range_cache" / split / kind
        actual = 0
        digest = hashlib.sha256()
        for idx in range((total + CHUNK - 1) // CHUNK):
            path = folder / f"{idx:05d}.bin"
            if not path.is_file():
                break
            data = path.read_bytes()
            if len(data) != min(CHUNK, total - actual):
                raise ValueError(f"Chunk size mismatch {split}/{kind}/{idx}")
            digest.update(data)
            actual += len(data)
        complete = actual == total
        match = digest.hexdigest() == lfs["oid"] if complete else None
        rows.append({"split":split,"kind":kind,"pinned_revision":REVISION,"expected_size":total,
                    "contiguous_cached_bytes":actual,"full_lfs_sha256":lfs["oid"],
                    "complete":complete,"whole_archive_sha256_verified":match})
        if complete and not match:
            raise ValueError(f"Complete file hash mismatch {archive}")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--splits",nargs="+",default=["train","val","test"])
    args = cli.parse_args()
    result = [item for split in args.splits for item in verify(split,args.root)]
    print(json.dumps(result,indent=2))