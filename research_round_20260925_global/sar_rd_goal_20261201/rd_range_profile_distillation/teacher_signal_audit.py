"""Check whether the frozen focused teacher itself localizes the reference range."""
import argparse
import json
from pathlib import Path

import numpy as np

from profile_distill import FIT_DAYS, HELD_DAYS, HERE, TRUTH, digest, soft_targets


def measure(p):
    columns = np.arange(p.shape[-1])
    distances = abs(columns[None, :] - TRUTH[:, None])
    inside = distances <= 2
    mode_error = abs(np.argmax(p, axis=-1) - TRUTH)
    centroid_error = abs(p @ columns - TRUTH)
    return {
        "n_ships": int(len(p)),
        "windows_per_ship": int(len(TRUTH)),
        "mode_mae_cols": float(mode_error.mean()),
        "mode_hit_within_two": float((mode_error <= 2).mean()),
        "centroid_mae_cols": float(centroid_error.mean()),
        "centroid_hit_within_two": float((centroid_error <= 2).mean()),
        "soft_mass_within_two": float((p * inside).sum(axis=-1).mean()),
        "uniform_soft_mass_within_two": float(inside.mean()),
    }


def audit(cohort):
    base = HERE / "lock.json"
    scored = HERE / "results.json"
    if not base.is_file() or not scored.is_file():
        raise ValueError("requires completed core experiment and its early fit lock")
    with np.load(cohort, allow_pickle=False) as archive:
        day, y, split = (archive[k] for k in ("day", "y", "split"))
        views = archive["focused"]
    checks = {}
    for part, days, n in (("fit", FIT_DAYS, 93), ("held", HELD_DAYS, 119)):
        keep = (split == part) & (y == 1)
        assert int(keep.sum()) == n and tuple(sorted(set(day[keep]))) == days
        profile = soft_targets(views[keep])
        units = day[keep]
        checks[part] = {
            "combined": measure(profile),
            "per_parent": {d:measure(profile[units == d]) for d in days},
        }
    return {
        "core_fit_lock_sha256": digest(base), "scored_only_after_core_experiment": True,
        "teacher_fit_or_tuning_changed": False, "formal_confirmation_scored": False,
        "role": "focused-only teacher signal diagnostic under the same simulated slant-range shifts",
        "sets": checks,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", type=Path)
    cli.add_argument("output", type=Path)
    cfg = cli.parse_args()
    cfg.output.write_text(json.dumps(audit(cfg.cohort), indent=2, allow_nan=False)+"\n", encoding="utf-8")

