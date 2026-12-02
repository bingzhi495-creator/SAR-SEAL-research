"""Measure same-pass focused and RD chips at the frozen West African candidate centers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import stat

import numpy as np


HERE = Path(__file__).resolve().parent
DAYS = ("20200719", "20200724", "20200824", "20200910")
EARLY = DAYS[:2]
RADIUS = 4
SIDE = 2 * RADIUS + 1
BLOCK = 512


def ordinary(path):
    for part in (path, *path.parents):
        linked = getattr(part.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if part.name.casefold() in {"private", "frozen"} or part.is_symlink() or linked:
            raise ValueError(f"Expected an ordinary research copy: {part}")
    return path


def load(path):
    return np.load(ordinary(path), allow_pickle=False)


def candidate_tables(data, day):
    with load(data / "paired_dense_teacher" / f"{day}_calls.npz") as original:
        calls = {"full": original["ordinary"]}
    with load(data / "rd_masked_patch_rank" / f"{day}_patches.npz") as baseline:
        if day in EARLY:
            with load(data / "peak_aligned_identity" / f"{day}_blind.npz") as source:
                calls = {"train": source["calls"], **calls}
        else:
            with load(data / "paired_dense_teacher" / f"{day}_sub_calls.npz") as original:
                calls["sub"] = original["ordinary"]
        for scope, rows in calls.items():
            np.testing.assert_array_equal(rows, baseline[f"{scope}_calls"])
            assert rows.ndim == 2 and rows.shape[1] == 3 and np.isfinite(rows).all()
            assert np.all(np.diff(rows[:, 0]) <= 0)
            np.testing.assert_array_equal(rows[:, 1:], rows[:, 1:].astype(int))
    return calls


def extract(data, day):
    calls = candidate_tables(data, day)
    source = data / ("ossdd_dense_detector" if day in EARLY else "dense_later_replay") / day
    polar = data / "dense_polar_channels" / day
    files = set(json.loads(ordinary(source / "grid.json").read_bytes())["files"])
    dual_files = set(json.loads(ordinary(polar / "grid.json").read_bytes())["files"])
    offsets = np.arange(-RADIUS, RADIUS + 1)
    locations = defaultdict(lambda: defaultdict(list))
    patches = {}
    for scope, rows in calls.items():
        shape = (len(rows), SIDE, SIDE)
        patches[scope] = {
            "calls": rows,
            "focus": np.zeros(shape, dtype=np.float32),
            "rd": np.zeros(shape, dtype=np.float32),
            "mask": np.zeros(shape, dtype=bool),
        }
        for slot, (row, col) in enumerate(rows[:, 1:].astype(int)):
            tile = f"{row // BLOCK * BLOCK}_{col // BLOCK * BLOCK}.npz"
            locations[tile][scope].append((slot, row, col))
    if not set(locations) <= files & dual_files:
        raise ValueError("An original candidate belongs to a missing focused or dual-polarization tile")
    for filename, scopes in locations.items():
        with load(source / filename) as image, load(polar / filename) as dual:
            for key in ("offset", "core", "domain"):
                np.testing.assert_array_equal(image[key], dual[key])
            rd, focus, domain = (image[key] for key in ("rd", "focused", "domain"))
            np.testing.assert_array_equal(rd, dual["vh"])
            assert focus.shape == rd.shape == domain.shape
            assert focus.dtype == rd.dtype == np.float32 and domain.dtype == bool
            assert np.isfinite(focus[domain]).all() and np.isfinite(rd[domain]).all()
            r0, c0 = image["offset"]
            top, left, height, width = image["core"]
        for scope, items in scopes.items():
            ids, row, col = np.asarray(items).T
            row, col = row - r0, col - c0
            assert np.all((row >= top) & (row < top + height) & (col >= left) & (col < left + width))
            y = row[:, None, None] + offsets[None, :, None]
            x = col[:, None, None] + offsets[None, None, :]
            assert np.all((y >= 0) & (y < domain.shape[0])) and np.all((x >= 0) & (x < domain.shape[1]))
            valid = domain[y, x]
            assert valid[:, RADIUS, RADIUS].all()
            dest = patches[scope]
            dest["mask"][ids] = valid
            dest["focus"][ids] = np.where(valid, focus[y, x], 0.)
            dest["rd"][ids] = np.where(valid, rd[y, x], 0.)
    for values in patches.values():
        assert values["mask"][:, RADIUS, RADIUS].all()
    return {f"{scope}_{name}": arr for scope, fields in patches.items() for name, arr in fields.items()}


def write(data, day, values):
    output = data / HERE.name
    output.mkdir(exist_ok=True)
    ordinary(output)
    target = output / f"{day}_patches.npz"
    temporary = target.with_suffix(".part")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **values)
    with load(temporary) as receipt:
        assert set(receipt.files) == set(values)
        for key, arr in values.items():
            np.testing.assert_array_equal(arr, receipt[key])
    temporary.replace(target)
    for key, mask in values.items():
        if key.endswith("_mask"):
            print(day, key, len(mask), int(mask.all(axis=(1, 2)).sum()),
                  int((mask.sum(axis=(1, 2)) >= 41).sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("day", nargs="*", metavar="DAY", help="Subset of the four registered dates")
    args = parser.parse_args()
    if any(day not in DAYS for day in args.day) or len(set(args.day)) != len(args.day):
        parser.error("Each date must appear at most once and be one of: " + ", ".join(DAYS))
    for date in args.day or DAYS:
        write(args.data.absolute(), date, extract(args.data.absolute(), date))

