"""Describe score and calibration changes by exchanging already-frozen cutoffs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scale_rank import HERE, SCORE, prior
from score_ground import metrics


def run(data):
    SCORE.scan.geolibs()
    lockfile = HERE / "thresholds.json"
    digest = hashlib.sha256(lockfile.read_bytes()).hexdigest()
    locks = prior.get(lockfile)["locks"]
    declared = prior.get(HERE / "pooled.json")
    refs_total, areas = defaultdict(int), defaultdict(float)
    cells = defaultdict(Counter)
    for day in prior.LATER:
        sets, aff, inv = SCORE.reference_sets(day, data)
        for domain in ("full_supported", "external_supported"):
            refs, area = sets[domain]
            refs_total[domain] += sum(k == "ship" for k, _ in refs)
            areas[domain] += area
            suffix = "" if domain == "full_supported" else "_sub"
            with np.load(data / HERE.name / f"{day}{suffix}_calls.npz") as scores:
                for score in ("ordinary", "combined"):
                    rows = SCORE.mark(scores[score], refs, aff, inv)
                    for cutoff in ("ordinary", "combined"):
                        t = locks[cutoff]["cal_recall80"]
                        cells[domain, score, cutoff].update(k for s, k in rows if s >= t)
    report = {k: {} for k in refs_total}
    for (domain, score, cutoff), counts in cells.items():
        line = metrics(counts, refs_total[domain], areas[domain], locks[cutoff]["cal_recall80"])
        if score == cutoff:
            previous = declared[domain]["models"][score]["locked"]["cal_recall80"]
            assert all(previous[key] == value for key, value in line.items())
        report[domain][f"{score}_score__{cutoff}_july_cut"] = line
    assert digest == hashlib.sha256(lockfile.read_bytes()).hexdigest()
    (HERE / "cutoff_exchange.json").write_text(json.dumps(dict(
        note="Post hoc comparison of existing scores and thresholds; no selection on development labels.",
        thresholds_sha256=digest, results=report), indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
