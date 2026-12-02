"""Restore geometry-searchable public OpenSAR early VV members to a disposable local directory."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys
import tarfile
import time
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import shape
import zstandard


def selections(project, membership):
    geometry = project / "third_development_footprint"
    forday = {}
    for date in sorted({row[0] for row in membership.values()}):
        metadata = geometry if date == "20200511" else geometry / "additional" / date
        features = json.loads((metadata / "private/searchable.geojson").read_bytes())["features"]
        keep = {f["properties"]["id"] for f in features if not shape(f["geometry"]).is_empty}
        forday[date] = {k for k, row in membership.items() if row[0] == date and k in keep}
        assert forday[date] == keep
    return forday


def restore(project, destination, output):
    sys.path[:0] = [str(project), str(project / "early_dual_inputs")]
    from extra_vv import membership
    from scan_publisher_nonship import Snapshot

    table = membership(project)
    by_date = selections(project, table)
    named = {}
    for day, ids in by_date.items():
        (destination / day).mkdir(exist_ok=True, parents=True)
        for key in ids:
            date, product, header, expect_shape, member_name = table[key]
            assert day == date
            assert member_name not in named
            named[member_name] = (day, key, product, header, expect_shape)
    print("Expected nonempty physical footprints", {k: len(v) for k, v in by_date.items()}, flush=True)

    snapshot = Snapshot(project / "intake_local/range_cache/train/range_compressed_rescaled")
    assert snapshot.limit == snapshot.total
    stored = Counter()
    all_zero = Counter()
    seen = set()
    start = time.monotonic()
    last_report = start
    with zstandard.ZstdDecompressor().stream_reader(snapshot, closefd=False) as read:
        with tarfile.open(fileobj=read, mode="r|", bufsize=2**20) as archive:
            for member in archive:
                now = time.monotonic()
                if now - last_report >= 15:
                    gb = snapshot.offset / 1e9
                    print(f"Verified {len(seen)}/{len(named)} arrays from {gb:.2f} GB "
                          f"after {now - start:.0f} s", dict(sorted(stored.items())), flush=True)
                    last_report = now
                name = Path(member.name).name
                if name not in named:
                    continue
                assert name not in seen and member.isfile() and 0 < member.size < 16_000_000
                day, key, product, header, size = named[name]
                assert ET.parse(header).findtext("SARData/SARProduct") == product
                payload = archive.extractfile(member).read()
                raw = np.load(io.BytesIO(payload), allow_pickle=False)
                assert list(raw.shape) == size and raw.shape[1] == 512
                assert raw.dtype == np.complex64 and np.isfinite(raw).all()
                all_zero[day] += int(not np.any(raw))
                path = destination / day / f"{key}.npy"
                if not path.is_file() or path.read_bytes() != payload:
                    pending = path.with_suffix(".npy.part")
                    pending.write_bytes(payload)
                    pending.replace(path)
                seen.add(name)
                stored[day] += 1
                if len(seen) == len(named):
                    break
    assert seen == set(named)
    summary = {
        "cohort": "all geometry-searchable charts from four public OpenSAR development passes",
        "revision": "e90a0c0465cfb8484b4f356ef968d976054f453a",
        "native_dtype": "complex64",
        "source_archive_bytes": snapshot.total,
        "source_bytes_read": snapshot.offset,
        "date_totals": {day: {"native_vv_arrays": stored[day], "native_vv_all_zero": all_zero[day]}
                        for day in sorted(stored)},
    }
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Completed", len(seen), "ordinary VV arrays", dict(sorted(stored.items())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "destination", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    restore(args.project.resolve(), args.destination, args.output)
