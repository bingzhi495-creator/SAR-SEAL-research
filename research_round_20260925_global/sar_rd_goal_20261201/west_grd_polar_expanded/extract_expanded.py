"""Measure public VV and VH for fixed May anchors or the four baseline dates."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_grd_polar_contrast"))
import extract_polar as existing
from may_inputs import anchors, scene_product

MAY = ("20200511", "20200514")
MAY_RANGE_CAP = 128 << 20


def write_arrays(path, arrays):
    pending = path.with_suffix(".npz.part")
    with pending.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(pending, allow_pickle=False) as copied:
        for name, values in arrays.items():
            np.testing.assert_array_equal(copied[name], values)
    pending.replace(path)


def run_may(data, project, archive, day):
    source = existing.read(HERE / "sources.json")[day]
    [asset] = source["groups"][2]
    calls, roles, zone, origin = anchors(data, project, day)
    assert source["zone"] == zone and source["slc_product"] == scene_product(project, day)
    offsets = existing.sampling_offsets()
    coords = origin + 20 * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5))
    points = coords[:, None, :] + offsets
    with ThreadPoolExecutor(max_workers=2) as pool:
        measured = list(pool.map(
            lambda channel: existing.sampler(asset, archive, zone, points, channel, MAY_RANGE_CAP),
            ("VV", "VH")))
    (vv, vv_receipt), (vh, vh_receipt) = measured
    features = existing.paired(vv, vh, offsets, ctrl=True)
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    write_arrays(folder / f"{day}_may.npz", dict(calls=calls, roles=roles, **features))
    coverage = {str(role): dict(admitted=int((roles == role).sum()),
                                paired=int((features["ready"] & (roles == role)).sum()))
                for role in (1, 2)}
    record = dict(day=day, limit_per_asset_bytes=MAY_RANGE_CAP, role_coverage=coverage,
                  role_codes={"known_nonship": 1, "ship": 2}, sources={"VV": vv_receipt, "VH": vh_receipt},
                  entire_image_written=False, formal_confirmation_read=False)
    (HERE / f"measurement_{day}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(day, coverage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("day", choices=(*MAY, *existing.DAYS))
    args = parser.parse_args()
    if args.day in MAY:
        run_may(args.data, args.project, args.archive, args.day)
    else:
        existing.HERE = HERE
        existing.run(args.data, args.project, args.archive, args.day)
