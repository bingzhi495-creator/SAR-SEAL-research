"""Recheck the frozen native RD gate using local spectral shift controls."""

from collections import Counter
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC / "west_branch_specific_native_apertures"
ANCESTOR = PUBLIC / "west_adaptive_complex_robust_location"
NESTED = PUBLIC / "west_pooled_ridge_nested_aperture"
POOLED = PUBLIC / "west_adaptive_two_flank_transfer"
RIDGE = PUBLIC / "west_adaptive_guard_ridge_prediction"
ARMS = ("same_frequency", "half_prf", "pooled64", "longest_ridge")
THRESHOLDS = (.025, .05, .10, .15, .20, .30)
QUOTAS = (.05, .10, .20)
SHIFTS = (-16, -8, 8, 16)
WIDTH = 128
FAR = np.array((16 - np.arange(6, 15, 2), 16 + np.arange(6, 15, 2)))
CENTER = (15, 16, 17)
NEAR = (11, 13, 19, 21)
POOL_THRESHOLD = .94
RIDGE_THRESHOLD = .70


def read(path):
    return json.loads(path.read_bytes())


def load(folder, name="study.py"):
    return SimpleNamespace(**runpy.run_path(str(folder / name)))


def normalized(values, axis):
    scale = values.sum(axis=axis, keepdims=True)
    return np.divide(values, scale, out=np.zeros_like(values), where=scale > 0)


def held_out(train, held):
    flank = np.sqrt(normalized(np.median(train[..., FAR], axis=3), axis=1))
    target = np.sqrt(normalized(
        np.stack((held[..., CENTER].sum(axis=2), held[..., NEAR].sum(axis=2)), axis=2), axis=1))

    def overlap(delta):
        return np.einsum("nfs,nft->nst", np.roll(flank, delta, axis=1), target)

    arms = []
    for shift in (0, WIDTH // 2):
        central = overlap(shift)
        neighborhood = np.mean([overlap(shift + offset) for offset in SHIFTS], axis=0)
        arms.append((central.min(axis=(1, 2)), (central - neighborhood).min(axis=(1, 2))))
    return np.asarray(arms).transpose(2, 0, 1)


def spectral_specificity(waves):
    waves = np.asarray(waves, dtype=np.complex128)
    half = waves.shape[1] // 2
    split = waves.reshape(len(waves), 2, half, 33)
    x = split * np.hanning(half)[None, None, :, None]
    powers = normalized(abs(np.fft.fft(x, n=WIDTH, axis=2))**2, axis=2)
    first, second = powers.transpose(1, 0, 2, 3)
    combined = np.minimum(held_out(first, second), held_out(second, first))
    overlap, excess = combined.transpose(2, 0, 1)
    return np.where(overlap > .80, excess, np.nan)


def observe(context, early_selection):
    core, rank = context["core"], context["rank"]
    file = context["filename"]
    prior = read(PARENT / file)["additional"]["scores"]["pooled64_ridge_longest"]
    candidates = {}
    parent_rejected = {}
    coverage = {}
    for day, (graph, calls, values) in context["retained"].items():
        old = (values[:, 2] > POOL_THRESHOLD) | (values[:, 3] > RIDGE_THRESHOLD)
        old_roles = core.role_array(graph, calls)
        breakdown = dict(Counter(old_roles[old]))
        assert breakdown == prior["by_day"][day]["withdrawn"]
        parent = graph.mark(calls[~old])
        assert core.identities(parent) == core.identities(context["marks"][day])
        kept = calls[~old]
        scores = values[~old, :2]
        candidates[day] = (graph, kept, scores, core.role_array(graph, kept), parent)
        parent_rejected[day] = breakdown
        coverage[day] = {arm: dict(Counter(candidates[day][3][np.isfinite(scores[:, j])]))
                         for j, arm in enumerate(ARMS[:2])}

    def evaluate(score_column=None, threshold=None, quotas=None):
        revised, audited = {}, {}
        for day, (graph, calls, scores, roles, parent) in candidates.items():
            remove = np.zeros(len(calls), dtype=bool)
            if score_column is not None and threshold is not None:
                values = scores[:, score_column]
                if quotas is None:
                    remove = values > threshold
                else:
                    finite = np.flatnonzero(np.isfinite(values))
                    order = finite[np.argsort(-values[finite], kind="stable")]
                    remove[order[:quotas[day]]] = True
            to_keep = graph.mark(calls[~remove])
            kept_id, parent_id = core.identities(to_keep), core.identities(parent)
            revised[day] = to_keep
            audited[day] = dict(withdrawn=dict(Counter(roles[remove])),
                                lost=len(parent_id - kept_id), gained=len(kept_id - parent_id))
        point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(revised), context["cut"],
                                                    context["count"], context["area"])
        return {"point": point, "by_day": audited}

    baseline = evaluate()
    assert prior["point"] == baseline["point"]
    trials = {arm: {str(t): evaluate(j, t) for t in THRESHOLDS}
              for j, arm in enumerate(ARMS[:2])}
    if file == "lock.json":
        chosen = {}
        for arm, table in trials.items():
            acceptable = []
            for t, measured in table.items():
                now, old = measured["point"], baseline["point"]
                false = now["breakdown"].get("explicit_nonship", 0)
                if (false < old["breakdown"].get("explicit_nonship", 0) and now["fp"] < old["fp"]
                        and all(not (x["lost"] or x["gained"]) for x in measured["by_day"].values())):
                    acceptable.append((false, now["fp"], -float(t), t))
            chosen[arm] = min(acceptable)[-1] if acceptable else None
        diagnostics = {}
    else:
        # The runner writes the calibration report to a temporary location,
        # so the early extra result is passed in this single invocation.
        chosen = early_selection.copy()
        assert set(chosen) == set(ARMS[:2])
        diagnostics = {}
        for t in QUOTAS:
            true = trials[ARMS[0]][str(t)]
            quotas = {day: sum(row["withdrawn"].values()) for day, row in true["by_day"].items()}
            shifted = evaluate(1, t, quotas)
            feasible = all(sum(shifted["by_day"][day]["withdrawn"].values()) == n
                           for day, n in quotas.items())
            diagnostics[str(t)] = dict(true=true, half_prf=shifted, exact_quotas=feasible)
    if file == "lock.json":
        early_selection.update(chosen)
    final = {arm: baseline if t is None else trials[arm][t] for arm, t in chosen.items()}
    return dict(baseline=baseline, trials=trials, selected=chosen, final=final, matched=diagnostics,
                inherited_withdrawals=parent_rejected, support_after_parent_gate=coverage,
                locked_before_late_read=True, late_test_is_independent_confirmation=False)



def main():
    upstream, pooled, ridge, nested = (load(ANCESTOR), load(POOLED, "two_flank.py"),
                                      load(RIDGE), load(NESTED, "nested_flank.py"))

    def measure(waves, *unused):
        short = nested.nested(waves, 64)
        specificity = spectral_specificity(short)
        # NaN from the protection condition identifies a non-eligible test arm,
        # while the ancestor reader uses finite rows to find the physical window.
        specificity = np.nan_to_num(specificity, nan=-2.)
        return np.column_stack((specificity, pooled.spectrum_scores(short)[:, 2], ridge.measure(waves)[:, 0]))

    early_selection = {}

    def report(context):
        state = context["retained"]
        for graph, calls, values in state.values():
            values[:, :2][values[:, :2] == -2.] = np.nan
        return observe(context, early_selection)

    with patch.dict(upstream.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=(),
                    EXTRA_REPORT=report, measure=measure, MATCHED=(), LIMITS=())):
        upstream.main()


if __name__ == "__main__":
    main()
