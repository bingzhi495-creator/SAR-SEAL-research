"""Compare like-indexed amplitude projections. Publish only aggregate numerical differences."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, views):
    measured = {p.stem: p for p in views.glob("*.npy")}
    original = {p.stem: p for p in reference.glob("*.npy")}
    if measured.keys() != original.keys() or len(measured) != 311:
        raise ValueError("Both projection sets must contain the same 311 validation charts")
    values = []
    for key, path in measured.items():
        a = np.load(original[key], allow_pickle=False).astype(np.float64)
        b = np.load(path, allow_pickle=False).astype(np.float64)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Incompatible projection arrays")
        total = np.square(a).sum()
        if total == 0:
            raise ValueError("Undefined relative RMS for reference with zero energy")
        values.append(float(np.sqrt(np.square(a-b).sum() / total)))
    return dict(split="validation", charts=len(values), median_relative_rms=float(np.median(values)),
                maximum_relative_rms=max(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "views", "summary"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.summary.write_text(json.dumps(compare(args.reference, args.views), indent=2) + "\n",
                            encoding="utf-8")
