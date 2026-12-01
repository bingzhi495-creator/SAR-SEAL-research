"""Read every validation VH patch and XML from the completed public archive cache."""
import argparse
from pathlib import Path
import sys
import re
import tarfile

import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scan_publisher_nonship import Snapshot
from acquire_positive import write_atomic


def unpack(intake, destination):
    destination.mkdir(parents=True, exist_ok=True)
    sets = []
    for kind, regex in (
        ("range_compressed_rescaled", r"s1[a-z]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy"),
        ("labels", r"DB_OPENSAR_VD_(\d+)\.xml"),
    ):
        seen = set()
        reader = Snapshot(intake / "range_cache" / "val" / kind)
        if reader.limit != reader.total:
            raise ValueError("Full validation archive is required")
        with zstandard.ZstdDecompressor().stream_reader(reader, closefd=False) as decoded:
            with tarfile.open(fileobj=decoded, mode="r|") as archive:
                for member in archive:
                    name = Path(member.name).name
                    match = re.fullmatch(regex, name)
                    if not match or not member.isfile():
                        continue
                    idx = int(match[1])
                    if idx in seen or not 0 < member.size < 16_000_000:
                        raise ValueError("Unexpected duplicate or size: " + name)
                    seen.add(idx)
                    write_atomic(destination / name, archive.extractfile(member).read())
        sets.append(seen)
    if sets[0] != sets[1] or len(sets[0]) != 311:
        raise ValueError(f"Unexpected validation coverage {len(sets[0])} / {len(sets[1])}")
    print("Verified 311 original validation VH/XML pairs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("intake", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    unpack(args.intake, args.destination)
