"""Reconstruct and check the 300-equivalent prefix on all ordinary fitting folds."""
import argparse
import json
from pathlib import Path

import numpy as np

import duration as study


def verify(project, data):
    rows, _ = study.replay.prior.ordinary_selected(project, data)
    early = [row for row in rows if row["day"] in study.length.FIT]
    days = np.asarray([row["day"] for row in early])
    roles = np.asarray([row["label"] for row in early], dtype=np.int32)
    _, _, availability = study.old.early_views(early)
    previous = json.loads((study.PRIOR / "lock.json").read_text("utf8"))["folds"]
    full = json.loads((study.PRIOR / "results.json").read_text("utf8"))["full_fit"]
    receipt = {}
    for scope in (*sorted(set(days)), "full_fit"):
        keep = days != scope
        expected = full if scope == "full_fit" else previous[scope]
        by_seed = {}
        for seed in study.length.SEEDS:
            batches, shifts = study.make_schedule(availability[keep], roles[keep], seed, 500)
            count = expected["updates"]
            classes = len(study.old.SHIFTS)
            observed = np.bincount(shifts[:count].ravel(), minlength=classes).tolist()
            if observed != expected["shift_slots_by_seed"][str(seed)]:
                raise ValueError(f"300-equivalent folded exposure changed: {scope}/{seed}")
            if not availability[keep][batches, shifts].all():
                raise ValueError("Long schedule sampled unmeasured data")
            by_seed[str(seed)] = np.bincount(shifts.ravel(), minlength=classes).tolist()
        receipt[scope] = {"300_updates": count, "500_updates": len(batches),
                          "500_slots_by_seed": by_seed}
    return dict(scope_folds=receipt, acquired_shifts_available=availability.sum(0).tolist(),
                formal_confirmation_scored=False, reconstructed_300_slot_totals_exact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    actual = verify(args.project, args.data)
    recorded = study.HERE / "schedule_verification.json"
    if actual != json.loads(recorded.read_bytes()):
        raise ValueError("Recorded schedule verification changed")
    print("Verified exposure counts for three seeds and six ordinary scopes.", flush=True)


if __name__ == "__main__":
    main()
