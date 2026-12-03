"""Rebuild the ordinary held-out proposal offsets in exact paired-cohort order."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_rd_guard_center_sensitivity"))
from sensitivity import HELD, ordinary_proposal_offsets, ordinary_selected, proposal_file, supported_window
from materialize import make_views


ARMS = ("nearest", "largest_original_score")
WORK_NAME = "rd_range_distillation_work"


def check_cohort_order(path, rows):
    expected = {"y": [row["label"] for row in rows], "day": [row["day"] for row in rows],
                "iw": [row["iw"] for row in rows]}
    with np.load(path, allow_pickle=False) as cohort:
        for name, values in expected.items():
            if not np.array_equal(cohort[name], values):
                raise ValueError(f"cohort row order differs in {name}")
        if not np.array_equal(cohort["split"] == "held", [row["day"] in HELD for row in rows]):
            raise ValueError("cohort holdout flags differ")
        # Distinguish windows with identical date, role, and subswath metadata.
        reference = cohort["rd"]
        for index, row in enumerate(rows):
            views, _, _ = make_views(row["anchor"], row["bounds"])
            if not np.array_equal(views[1], reference[index]):
                raise ValueError(f"cohort native RD differs at row {index}")


def build_offsets(project, data, cohort_path):
    rows, _ = ordinary_selected(project, data)
    check_cohort_order(cohort_path, rows)
    vectors = {name: np.full((len(rows), 2), np.nan, dtype=np.float32) for name in ARMS}
    support = {name + "_supported": np.zeros(len(rows), dtype=bool) for name in ARMS}
    for day in HELD:
        proposals = json.loads(proposal_file(project, day).read_bytes())
        for index, row in enumerate(rows):
            if row["day"] != day:
                continue
            _, displacements = ordinary_proposal_offsets(row, proposals)
            geometry, y, x, _, _ = row["anchor"]
            for name, (_, dx, dt) in displacements.items():
                if not np.isfinite((dx, dt)).all():
                    raise ValueError("inactive or invalid historical displacement")
                vectors[name][index] = (dx, dt)
                support[name + "_supported"][index] = (
                    supported_window(geometry, y + dt / geometry.slope, x + dx, 128) is not None)
    reported = {name: int(np.isfinite(array).all(axis=1).sum()) for name, array in vectors.items()}
    measured = {name: int(array.sum()) for name, array in support.items()}
    if len(rows) != 306 or reported != dict(nearest=140, largest_original_score=140):
        raise ValueError("historical proposal cohort differs")
    if measured != dict(nearest_supported=136, largest_original_score_supported=137):
        raise ValueError("historical proposal native support differs")
    return {**vectors, **support}, {"rows": len(rows), "finite_associations": reported, "native_support": measured}


def save_private(output, arrays):
    with NamedTemporaryFile(suffix=".npz", dir=output.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(output)
    finally:
        if tmp.exists():
            tmp.unlink()


def compare_arrays(output, original):
    with np.load(output, allow_pickle=False) as left, np.load(original, allow_pickle=False) as right:
        if set(left.files) != set(right.files):
            raise ValueError("verification NPZ has different keys")
        for name in left.files:
            a, b = left[name], right[name]
            if a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=True):
                raise ValueError(f"verification differs for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, help="independent existing scratch sidecar to verify against")
    args = parser.parse_args()
    work = (args.data / WORK_NAME).resolve()
    cohort = work / "cohort.npz"
    output = args.output.resolve()
    if output.parent != work or output.suffix != ".npz" or output == cohort or output.exists():
        parser.error("output must be a new .npz file in the ordinary distillation work directory")
    if args.compare and (args.compare.resolve().parent != work or args.compare.resolve() == output):
        parser.error("verification requires a distinct sidecar in the same work directory")
    arrays, receipt = build_offsets(args.project, args.data, cohort)
    save_private(output, arrays)
    receipt["bytes"] = output.stat().st_size
    receipt["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    if args.compare:
        compare_arrays(output, args.compare)
        receipt["equal_arrays"] = True
        receipt["equal_bytes"] = output.read_bytes() == args.compare.read_bytes()
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
