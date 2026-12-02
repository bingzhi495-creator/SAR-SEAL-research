"""Check residual scores at the old detector cutoff, with locked scores as a control."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from rank import HERE, SCORE, prior
from score_ground import metrics


def run(data, folder):
    SCORE.scan.geolibs()
    prior.HERE = folder
    lock = folder / "thresholds.json"
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    saved = prior.get(lock)["locks"]
    cutoff = prior.get(HERE.parent / "dense_polar_channels" / "thresholds.json")[
        "locks"]["aligned"]["cal_recall80"]
    assert cutoff == saved["ordinary"]["cal_recall80"]
    reference = prior.get(folder / "pooled.json")
    report = {}
    for scope, suffix in (("full_supported", ""), ("external_supported", "_sub")):
        ships, area = 0, 0.
        old, locked = {}, {}
        for day in prior.LATER:
            sets, affine, inverse = SCORE.reference_sets(day, data)
            refs, day_area = sets[scope]
            ships += sum(role == "ship" for role, _ in refs)
            area += day_area
            with np.load(data / folder.name / f"{day}{suffix}_calls.npz") as scores:
                for name in scores.files:
                    rows = SCORE.mark(scores[name], refs, affine, inverse)
                    own = saved[name]["cal_recall80"]
                    old.setdefault(name, Counter()).update(label for value, label in rows
                                                          if value >= cutoff)
                    locked.setdefault(name, Counter()).update(label for value, label in rows
                                                             if value >= own)
        report[scope] = {}
        for name, counts in old.items():
            line = metrics(locked[name], ships, area, saved[name]["cal_recall80"])
            original = reference[scope]["models"][name]["locked"]["cal_recall80"]
            assert all(line[k] == original[k] for k in line)
            report[scope][name] = metrics(counts, ships, area, cutoff)
    assert digest == hashlib.sha256(lock.read_bytes()).hexdigest()
    prior.put("common_cutoff.json", dict(july_lock_sha256=digest, old_cutoff=cutoff,
        results=report, diagnostic="All models at the original frozen July cutoff."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--folder", default=HERE, type=Path)
    args = parser.parse_args()
    run(args.data, args.folder)
