"""Train the fixed RD heads and examine exactly matched, known-object pairs."""

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from phase_features import HERE, ARMS, model

FIT = HERE.parent/"west_nested_rd_rerank"
LOCKED = HERE.parent/"west_range_doppler_joint"/"compare_locked.py"
CALIPER = .15


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matches(calls, state, measured, beam, cutoff):
    result = []
    for s in np.unique(beam[measured]):
        keep = measured & (beam == s) & (calls[:, 0] >= cutoff)
        a = np.flatnonzero(keep & (state == "tp"))
        b = np.flatnonzero(keep & (state == "explicit_nonship"))
        diff = abs(calls[a, 0, None] - calls[b, 0][None, :])
        permitted = diff <= CALIPER
        row, col = linear_sum_assignment(np.where(permitted, diff, 1000.))
        good = permitted[row,col]
        result.extend(zip(a[row[good]], b[col[good]], strict=True))
    out = np.asarray(result, dtype=int).reshape(-1,2)
    assert len(out.flatten()) == len(set(out.flatten()))
    return out


def stats(v):
    v = np.asanyarray(v, dtype="f8")
    return dict(size=len(v), greater=int((v>1e-10).sum()), equal=int((abs(v)<=1e-10).sum()),
        median=float(np.median(v)) if len(v) else None)


def conditional(data):
    model.SCORE.scan.geolibs()
    model.prior.HERE = HERE
    cutoff = model.prior.get(HERE/"common_cutoff.json")["old_cutoff"]
    by_day = {}
    for day in model.prior.LATER:
        sets, aff, inv = model.SCORE.reference_sets(day, data)
        outcomes = {}
        for scope,suffix in (("full", ""), ("sub", "_sub")):
            key = "full_supported" if not suffix else "external_supported"
            refs, _ = sets[key]
            p = data/HERE.name
            with (np.load(p/f"{day}_features.npz", allow_pickle=False) as v,
                  np.load(p/f"{day}{suffix}_calls.npz", allow_pickle=False) as r):
                original = v[scope+"_calls"]
                np.testing.assert_array_equal(original,r["ordinary"])
                scores = v[scope+"_features"]
                beam = v[scope+"_beam"]
                measured = v[scope+"_measured"]
                labels = model.SCORE.mark(original, refs, aff, inv)
                classes = np.array([role for _,role in labels])
                np.testing.assert_array_equal([x for x,_ in labels], original[:,0])
                match = matches(original, classes, measured, beam, cutoff)
                positive, negative = match.T
                report = dict(fixed_pairs=len(match), original_score_gap=stats(
                    original[positive,0]-original[negative,0]), fixed_physical_pairs_by_subswath={
                        str(k): int((beam[positive] == k).sum()) for k in np.unique(beam[positive])},
                    normalized_feature_ship_minus_nonship={
                        mode: [stats(scores[positive,j,i]-scores[negative,j,i]) for i in range(4)]
                        for j,mode in enumerate(ARMS)})
                ix = np.lexsort((original[:,2], original[:,1]))
                restoration = np.argsort(ix)
                readout = {}
                for arm in r.files:
                    current = r[arm]
                    order = np.lexsort((current[:,2],current[:,1]))
                    np.testing.assert_array_equal(current[order,1:],original[ix,1:])
                    score = current[order,0][restoration]
                    delta = score - original[:,0]
                    readout[arm] = dict(fixed_pair_scores=stats(score[positive]-score[negative]),
                                        score_correction_only=stats(delta[positive]-delta[negative]))
                report["score_arms"] = readout
            outcomes[scope] = report
        by_day[day] = outcomes
    model.prior.put("conditional.json", dict(caliper_in_base_logit=CALIPER, old_cutoff=cutoff,
        matching="one to one maximum cardinality then minimum baseline gap within day and sub-swath",
        assignment_before_new_scores=True, by_day=by_day))


def run(stage, data):
    if stage in ("calibrate", "evaluate"):
        load_module(FIT/"rank.py", "copolar_rank").run(stage, data, HERE, ARMS, "phase")
    else:
        sys.path.insert(0, str(LOCKED.parent))
        load_module(LOCKED, "copolar_common").run(data, HERE)
        conditional(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate", "conditional"))
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    run(args.stage, args.data)


