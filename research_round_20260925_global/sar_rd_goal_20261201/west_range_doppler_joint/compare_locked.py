"""Replay all arms under the original frozen threshold on the same area and reference."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np

from axis_features import HERE, model
from score_ground import metrics


def run(data, folder):
    model.SCORE.scan.geolibs()
    saved = folder/"thresholds.json"
    digest = hashlib.sha256(saved.read_bytes()).hexdigest()
    old = model.prior.get(HERE.parent/"dense_polar_channels"/"thresholds.json")
    threshold = old["locks"]["aligned"]["cal_recall80"]
    reference, by_day = defaultdict(list), {}
    result, all_counts = defaultdict(dict), defaultdict(Counter)
    calls, fallback = 0, 0
    for day in model.prior.LATER:
        sets, aff, inv = model.SCORE.reference_sets(day, data)
        by_day[day] = {}
        for scope, suffix in (("full_supported", ""), ("external_supported", "_sub")):
            refs, area = sets[scope]
            known_vessels = sum(k == "ship" for k,_ in refs)
            reference[scope].append((known_vessels, area))
            by_day[day][scope] = {}
            cache = data/folder.name
            with (np.load(cache/f"{day}{suffix}_calls.npz", allow_pickle=False) as scores,
                  np.load(cache/f"{day}_features.npz", allow_pickle=False) as features):
                base = scores["ordinary"]
                key = "full" if not suffix else "sub"
                index = np.lexsort((base[:, 2], base[:, 1]))
                np.testing.assert_array_equal(base, features[key+"_calls"])
                masked = ~features[key+"_measured"][index]
                for arm in scores.files:
                    b = scores[arm]
                    row = np.lexsort((b[:, 2], b[:, 1]))
                    np.testing.assert_array_equal(b[row, 1:], base[index, 1:])
                    np.testing.assert_array_equal(b[row][masked, 0], base[index][masked, 0])
                    assert np.all(b[row, 0] <= base[index, 0])
                    calls += len(b)
                    fallback += int(masked.sum())
                    rows = model.SCORE.mark(b, refs, aff, inv)
                    counter = Counter(k for s,k in rows if s >= threshold)
                    all_counts[scope, arm].update(counter)
                    by_day[day][scope][arm] = metrics(counter, known_vessels, area, threshold)
    for (scope, arm), counter in all_counts.items():
        vessels, area = np.array(reference[scope]).sum(axis=0)
        result[scope][arm] = metrics(counter, int(vessels), float(area), threshold)
    old_report = model.prior.get(HERE.parent/"west_disjoint_consensus_rank"/"common_cutoff.json")
    assert all(v["ordinary"] == old_report["results"][scope]["ordinary"] for scope,v in result.items())
    assert hashlib.sha256(saved.read_bytes()).hexdigest() == digest
    model.prior.HERE = folder
    model.prior.put("common_cutoff.json", dict(july_lock_sha256=digest, old_cutoff=threshold,
        full_and_external_candidate_rows_rechecked=calls, exact_original_fallback_checks=fallback,
        results=result, by_day=by_day))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--study", choices=(HERE.name, "west_pulse_mamba", "west_long_pulse_mamba"), default=HERE.name)
    args = cli.parse_args()
    run(args.data, HERE.parent/args.study)

