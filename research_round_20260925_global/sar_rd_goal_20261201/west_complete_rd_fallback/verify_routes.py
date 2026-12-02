"""Verify every routing decision and measure the same-support sequence-only control."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bridge import HERE, LATER, model
from score_ground import metrics


def coords(a):
    i = np.lexsort((a[:, 2], a[:, 1]))
    return a[i], i


def check(data):
    model.SCORE.scan.geolibs()
    model.prior.HERE = HERE
    cutoff = model.prior.get(HERE/"common_cutoff.json")["old_cutoff"]
    combined = defaultdict(Counter)
    areas = defaultdict(float)
    refs_total = Counter()
    after = defaultdict(dict)
    for day in LATER:
        cases, aff, inv = model.SCORE.reference_sets(day, data)
        for scope, tag, suffix in (("full_supported", "full", ""), ("external_supported", "sub", "_sub")):
            refs, area = cases[scope]
            count = sum(k == "ship" for k,_ in refs)
            areas[scope] += area
            refs_total[scope] += count
            caches = data/HERE.name
            with (np.load(caches/f"{day}{suffix}_calls.npz", allow_pickle=False) as calls,
                  np.load(caches/f"{day}_native.npz", allow_pickle=False) as native,
                  np.load(data/"west_pulse_mamba"/f"{day}_features.npz", allow_pickle=False) as earlier):
                baseline, order = coords(calls["ordinary"])
                flags = native[tag+"_measured"][order]
                nine = earlier[tag+"_measured"][order]
                np.testing.assert_array_equal(native[tag+"_calls"][order], baseline)
                np.testing.assert_array_equal(earlier[tag+"_calls"][order], baseline)
                assert not np.any(nine & ~flags)
                assert not np.any(~flags & (baseline[:, 0] >= cutoff))
                score = {}
                for mode in calls.files:
                    ranked, _ = coords(calls[mode])
                    np.testing.assert_array_equal(ranked[:, 1:], baseline[:, 1:])
                    score[mode] = ranked[:, 0]
            assert np.all(score["three_stage"] < score["ordinary"])
            np.testing.assert_array_equal(score["three_stage"][~nine], score["single_plus_dense"][~nine])
            for name in ("three_stage", "three_stage_wrong", "three_stage_scalar", "single_plus_dense"):
                np.testing.assert_array_equal(score[name][~flags], score["dense_only"][~flags])
            for name in ("three_stage_wrong", "three_stage_scalar"):
                np.testing.assert_array_equal(score[name][nine], score["three_stage"][nine])
            np.testing.assert_array_equal(score["single_no_fallback"][~flags], baseline[~flags, 0])
            sequence = np.where(nine, score["three_stage"], baseline[:, 0])
            source = np.column_stack((sequence, baseline[:, 1:]))
            order = np.argsort(-source[:, 0], kind="stable")
            marked = model.SCORE.mark(source[order], refs, aff, inv)
            tallies = Counter(k for score_,k in marked if score_ >= cutoff)
            combined[scope].update(tallies)
            after[day][scope] = dict(candidate_count=len(baseline), sequence_supported=int(nine.sum()),
                native_supported=int(flags.sum()), routed_scores_changed=int((score["three_stage"]<baseline[:,0]).sum()),
                original_calls_at_threshold=int((baseline[:, 0] >= cutoff).sum()),
                original_calls_at_threshold_missing_native=int((~flags & (baseline[:,0]>=cutoff)).sum()),
                sequence_only_with_identical_nine_geometry=metrics(tallies, count, area, cutoff))
    final = {scope: metrics(v, refs_total[scope], areas[scope], cutoff)
             for scope,v in combined.items()}
    model.prior.put("verification.json", dict(all_fixed_candidate_sites_equal=True,
        exact_route_origins_verified=True, by_day=after,
        sequence_only_with_identical_nine_geometry=final))
    print({scope:(v["tp"], v["fp"]) for scope,v in final.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    check(cli.parse_args().data)

