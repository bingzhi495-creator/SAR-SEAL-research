"""Test complex range-flank prediction on the fixed native-RD alarm ledger."""
from collections import Counter
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("synchronous", "time_shift", "column_swap", "pooled64", "longest_ridge")
THRESHOLDS = (.1, .2, .3, .4, .5, .6, .7)
DIAGNOSTICS = (.1, .3, .5)
TARGET = (15, 16, 17)
FLANK = (9, 12, 20, 23)
PERMUTE = (1, 0, 3, 2)
FIT_PRECISION = .05


def prediction_scores(waves):
    waves = np.asarray(waves, dtype=np.complex128)
    n = len(waves)
    if waves.shape[1:] != (64, 33):
        return np.full((n, 3), np.nan), np.zeros(n, bool)
    u = waves[..., FLANK].reshape(n, 2, 32, 4)
    y = waves[..., TARGET].reshape(n, 2, 32, 3)
    hermitian = u.conj().swapaxes(-1, -2)
    norm = np.mean(abs(u)**2, axis=(-1, -2)) * 32
    energy = np.sum(abs(y)**2, axis=(-1, -2))
    support = np.isfinite(norm).all(axis=1) & np.isfinite(energy).all(axis=1)
    support &= (norm > 0).all(axis=1) & (energy > 0).all(axis=1)
    out = np.full((n, 3), np.nan)
    if not support.any():
        return out, support
    u, y = u[support], y[support]
    hermitian = hermitian[support]
    scale = norm[support]
    eye = np.eye(4, dtype=np.complex128)
    weight = np.linalg.solve(hermitian @ u + FIT_PRECISION * scale[..., None, None] * eye,
                            hermitian @ y)
    variants = (u, np.roll(u, 16, axis=2), u[..., PERMUTE])
    risk = np.stack([np.sum(abs(y - x @ weight[:, ::-1])**2, axis=(-1, -2)) for x in variants], axis=-1)
    out[support] = np.min(1 - risk / energy[support, :, None], axis=1)
    return out, support


def gather(context, selection, common):
    core, rank = context["core"], context["rank"]
    filename = context["filename"]
    prior = common.read(PUBLIC / "west_branch_specific_native_apertures" / filename)
    old = prior["additional"]["scores"]["pooled64_ridge_longest"]
    subsets = {}
    for day, (graph, calls, values) in context["retained"].items():
        drop = (values[:, -2] > common.POOL_THRESHOLD) | (values[:, -1] > common.RIDGE_THRESHOLD)
        roles = core.role_array(graph, calls)
        got = dict(Counter(roles[drop]))
        assert got == old["by_day"][day]["withdrawn"]
        kept = calls[~drop]
        match = graph.mark(kept)
        assert core.identities(match) == core.identities(context["marks"][day])
        scores = values[~drop, :3]
        scores[scores == -1.e10] = np.nan
        assert np.equal(np.isfinite(scores), np.isfinite(scores[:, :1])).all()
        role = core.role_array(graph, kept)
        subsets[day] = graph, kept, scores, match, role

    def point(arm=None, cutoff=None, quota=None):
        histories, per_day = {}, {}
        for day, (g, calls, scores, prior_match, role) in subsets.items():
            remove = np.zeros(len(calls), dtype=bool)
            if arm is not None and cutoff is not None:
                v = scores[:, arm]
                if quota is None:
                    remove = v > cutoff
                else:
                    finite = np.flatnonzero(np.isfinite(v))
                    ordered = finite[np.argsort(-v[finite], kind="stable")]
                    assert len(ordered) >= quota[day]
                    remove[ordered[:quota[day]]] = True
            match = g.mark(calls[~remove])
            new_ids, old_ids = core.identities(match), core.identities(prior_match)
            histories[day] = match
            per_day[day] = dict(removed=dict(Counter(role[remove])),
                                gained=len(new_ids-old_ids), lost=len(old_ids-new_ids))
        result = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(histories),
                                                    context["cut"], context["count"], context["area"])
        return dict(point=result, per_day=per_day)

    baseline = point()
    assert baseline["point"] == old["point"]
    trials = {label: {str(t):point(k,t) for t in THRESHOLDS} for k,label in enumerate(ARMS[:3])}
    histogram = {}
    for day, (_, _, scores, _, role) in subsets.items():
        histogram[day] = {}
        for tag in sorted(set(role)):
            part = scores[role == tag]
            good = part[np.isfinite(part[:, 0])]
            histogram[day][tag] = dict(total=len(part), supported=len(good),
               score_min_median_max=np.quantile(good,[0,.5,1.],axis=0).tolist() if len(good) else None)
    diagnostics = {}
    if filename == "lock.json":
        for label, table in trials.items():
            options = []
            for t, info in table.items():
                before = baseline["point"]
                now = info["point"]
                count = now["breakdown"].get("explicit_nonship",0)
                change = sum(x["lost"]+x["gained"] for x in info["per_day"].values())
                if not change and now["fp"] < before["fp"] and count < before["breakdown"].get("explicit_nonship",0):
                    options.append((count,now["fp"],-float(t),t))
            selection[label] = min(options)[-1] if options else None
    else:
        assert set(selection)==set(ARMS[:3])
        for t in DIAGNOSTICS:
            main = trials["synchronous"][str(t)]
            quota = {d:sum(x["removed"].values()) for d,x in main["per_day"].items()}
            diagnostics[str(t)] = dict(synchronous=main, **{
                label:point(k,t,quota) for k,label in enumerate(ARMS[1:3], start=1)})
    final = {name: baseline if cutoff is None else trials[name][cutoff] for name,cutoff in selection.items()}
    return dict(parent=baseline, thresholds=selection.copy(), frozen=final, trials=trials,
                diagnostics_equal_number=diagnostics, score_distributions=histogram,
                historical_independent_formal_area_km2=0, label_training_updates=0)


def main():
    toolkit = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_native_flank_spectral_specificity" / "specificity.py")))
    upstream = toolkit.load(toolkit.ANCESTOR)
    lighter = toolkit.load(toolkit.POOLED, "two_flank.py")
    ridge = toolkit.load(toolkit.RIDGE)
    nested = toolkit.load(toolkit.NESTED, "nested_flank.py")
    selected = {}

    def features(waves, *unused):
        short = nested.nested(waves, 64)
        value, _ = prediction_scores(short)
        return np.column_stack((np.nan_to_num(value, nan=-1.e10), lighter.spectrum_scores(short)[:,2],
                                ridge.measure(waves)[:,0]))

    with patch.dict(upstream.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=(),
            EXTRA_REPORT=lambda ctx: gather(ctx, selected, toolkit), measure=features, MATCHED=(), LIMITS=())):
        upstream.main()


if __name__ == "__main__":
    main()
