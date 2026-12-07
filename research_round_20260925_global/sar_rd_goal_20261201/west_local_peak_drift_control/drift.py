"""Evaluate frequency changes on a fixed native RD set with matched controls."""
from collections import Counter
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
COMMON = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_native_flank_spectral_specificity/specificity.py")))
ARMS = ("near_synchronous", "near_exchanged", "far_synchronous", "near_constant",
        "pooled64", "longest_ridge")
THRESHOLDS = (.25, .40, .55, .70, .80, .90, .95)
QUOTAS = (.40, .70, .90)
WIDTH = 128
NATURAL = 4
N_PULSE = 64
COLS = (COMMON.CENTER, COMMON.NEAR, tuple(COMMON.FAR.ravel()))


def wrapped(x):
    return (x + WIDTH / 2) % WIDTH - WIDTH / 2


def peak_location(power):
    f = np.argmax(power, axis=-1)
    offsets = (f[..., None] + np.array([-1, 0, 1])) % WIDTH
    left, best, right = np.moveaxis(np.take_along_axis(power, offsets, axis=-1), -1, 0)
    curvature = 2. * (left + right - 2. * best)
    delta = np.divide(left - right, curvature, out=np.zeros_like(best), where=curvature < 0.)
    good = (best >= 4 * power.mean(axis=-1)) & (best > 0.)
    return (f + np.clip(delta, -.5, .5)) % WIDTH, good


def scores(waves):
    waves = np.asarray(waves, dtype=np.complex128)
    if waves.shape[1] != N_PULSE:
        return np.full((len(waves), len(ARMS) - 2), np.nan)
    x = waves.reshape(len(waves), 2, N_PULSE // 2, 33)
    power = abs(np.fft.fft(x * np.hanning(N_PULSE // 2)[None, None, :, None], n=WIDTH, axis=2))**2
    per_col = COMMON.normalized(power, 2)
    groups = np.stack([per_col[..., columns].mean(axis=-1) for columns in COLS], axis=2)
    peak, good = peak_location(groups)
    center, near, far = peak.transpose(2, 0, 1)
    near_avg = (near[:, 0] + .5 * wrapped(near[:, 1] - near[:, 0])) % WIDTH
    comparison = np.stack((near, near[:, ::-1], far, np.repeat(near_avg[:, None], 2, axis=1)), axis=1)
    error = wrapped(center[:, None, :] - comparison)
    size = np.mean(error**2, axis=2)
    mismatch = wrapped(error[:, :, 1] - error[:, :, 0])
    value = np.exp(-.5 * (size + mismatch**2) / NATURAL**2)
    return np.where(good.all(axis=(1, 2))[:, None], value, np.nan)


def audit(context, selection):
    file = context["filename"]
    core, rank = context["core"], context["rank"]
    parent_report = COMMON.read(COMMON.PARENT / file)["additional"]["scores"]["pooled64_ridge_longest"]
    arms = ARMS[:-2]
    candidates = {}
    support = {}
    for day, (graph, calls, data) in context["retained"].items():
        withdraw = (data[:, -2] > COMMON.POOL_THRESHOLD) | (data[:, -1] > COMMON.RIDGE_THRESHOLD)
        old_roles = core.role_array(graph, calls)
        assert dict(Counter(old_roles[withdraw])) == parent_report["by_day"][day]["withdrawn"]
        kept, vals = calls[~withdraw], data[~withdraw, :-2]
        references = graph.mark(kept)
        assert core.identities(references) == core.identities(context["marks"][day])
        roles = core.role_array(graph, kept)
        common = vals[:, 0] >= 0
        assert np.equal(common[:, None], vals >= 0).all()
        support[day] = dict(Counter(roles[common]))
        candidates[day] = (graph, kept, vals, roles, references)

    def evaluate(j=None, cutoff=None, quota=None):
        revisions, by_day = {}, {}
        for day, (graph, kept, vals, roles, before) in candidates.items():
            drop = np.zeros(len(kept), dtype=bool)
            if cutoff is not None and j is not None:
                arm = vals[:, j]
                finite = np.flatnonzero(arm >= 0)
                if quota is None:
                    drop = arm > cutoff
                else:
                    order = finite[np.argsort(-arm[finite], kind="stable")]
                    assert len(order) >= quota[day]
                    drop[order[:quota[day]]] = True
            after = graph.mark(kept[~drop])
            i0, i1 = core.identities(before), core.identities(after)
            revisions[day] = after
            by_day[day] = dict(withdrawn=dict(Counter(roles[drop])), lost=len(i0-i1), gained=len(i1-i0))
        score = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(revisions), context["cut"],
                                                    context["count"], context["area"])
        return {"point": score, "by_day": by_day}

    baseline = evaluate()
    assert baseline["point"] == parent_report["point"]
    trials = {arm: {str(t): evaluate(j, t) for t in THRESHOLDS} for j, arm in enumerate(arms)}
    matched = {}
    if file == "lock.json":
        base = baseline["point"]
        for arm, table in trials.items():
            options = []
            for t, info in table.items():
                point = info["point"]
                false = point["breakdown"].get("explicit_nonship", 0)
                if (false < base["breakdown"]["explicit_nonship"] and point["fp"] < base["fp"]
                        and all(x["lost"] == x["gained"] == 0 for x in info["by_day"].values())):
                    options.append((false, point["fp"], -float(t), t))
            selection[arm] = min(options)[-1] if options else None
    else:
        assert set(selection) == set(arms)
        for t in map(str, QUOTAS):
            real = trials[arms[0]][t]
            quota = {day: sum(row["withdrawn"].values()) for day, row in real["by_day"].items()}
            matched[t] = {arms[0]: real, **{arm: evaluate(j, float(t), quota)
                                           for j, arm in enumerate(arms) if j != 0}}
    final = {arm: baseline if t is None else trials[arm][t] for arm, t in selection.items()}
    return dict(baseline=baseline, support=support, selected=selection.copy(), trials=trials,
                final=final, matched=matched, formal_confirmation_scored=False)


def main():
    ancestor, pool, ridge, nested = (COMMON.load(COMMON.ANCESTOR), COMMON.load(COMMON.POOLED, "two_flank.py"),
        COMMON.load(COMMON.RIDGE), COMMON.load(COMMON.NESTED, "nested_flank.py"))
    selection = {}

    def features(waves, *unused):
        short = nested.nested(waves, N_PULSE)
        new = np.nan_to_num(scores(short), nan=-1.)
        return np.column_stack((new, pool.spectrum_scores(short)[:, 2], ridge.measure(waves)[:, 0]))

    with patch.dict(ancestor.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=(),
            EXTRA_REPORT=lambda context: audit(context, selection), measure=features, MATCHED=(), LIMITS=())):
        ancestor.main()


if __name__ == "__main__":
    main()
