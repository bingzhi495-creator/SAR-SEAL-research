"""Test measured radial background against its reversed and one-ring controls."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / 'west_stationary_center_coherence'
POWER = PUBLIC / 'west_empirical_polarimetric_admission'
FILES = ('lock.json', 'results.json')
ARMS = ('pedestal', 'reverse', 'near', 'far')
THRESHOLDS = (-1., -.5, 0., .25, .5, .75, 1., 2.)
QUOTAS = (.01, .02, .05, .10)
PLAUSIBILITY = (0., .25, .50, 1.)


def radial_scores(center, rings):
    peak = np.nanquantile(center, .75, axis=2, method='linear')
    inner, outer = (np.where(mask[:, None, :], x, np.nan) for x, mask in rings)
    n = np.nanmedian(inner, axis=2)
    f = np.nanmedian(outer, axis=2)
    spread = np.maximum(1.4826 * np.nanmedian(abs(outer - f[..., None]), axis=2), .25)
    d = n - f
    context = [peak - n - np.maximum(d, 0.), peak - n - np.maximum(-d, 0.), peak - n, peak - f]
    return np.column_stack([(s / spread).mean(axis=1) for s in context])


def risk(original, new):
    known = sum(original.get(role, 0) - new.get(role, 0) for role in ('explicit_nonship', 'duplicate'))
    unknown = original.get('unmatched', 0) - new.get('unmatched', 0)
    return {str(p): dict(false_alert_reduction=known + (1. - p) * max(0, unknown),
                         removed_potentially_true_alerts=p * max(0, unknown)) for p in PLAUSIBILITY}


def selected_rows(values, threshold=None, quota=None):
    if quota is None:
        return values < threshold if threshold is not None else np.zeros(len(values), dtype=bool)
    supported = np.flatnonzero(np.isfinite(values))
    order = supported[np.argsort(values[supported], kind='stable')]
    result = np.zeros(len(values), dtype=bool)
    result[order[:quota]] = True
    return result


def summarize(base, rank, scenes, cut, n, area, arm=None, threshold=None, fraction=None):
    arms = {d: (g, rows, values, marks) for d, (g, rows, values, marks) in scenes.items()}
    changes, marks, totals = {}, {}, Counter()
    for d, (graph, rows, values, original) in arms.items():
        quota = None if fraction is None else int(np.isfinite(values[:, 0]).sum() * fraction)
        selected = (np.zeros(len(rows), dtype=bool) if arm is None else
                    selected_rows(values[:, ARMS.index(arm)], threshold, quota))
        picked = graph.mark(rows[~selected])
        before, new = base.identities(original), base.identities(picked)
        hit = set(graph.order[tuple(row[1:])] for row in rows[selected])
        dropped = Counter(role for _, role, _, index in original if index in hit)
        marks[d] = picked
        totals.update(dropped)
        changes[d] = dict(lost=len(before - new), gained=len(new - before), removed=sum(dropped.values()),
                          removed_roles=dict(dropped))
    current = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, n, area)
    return dict(point=current, identity=changes, removed_roles=dict(totals), uncertainty=risk(totals, {}))


def run(project, data, out):
    base = SimpleNamespace(**runpy.run_path(str(BASE / 'study.py')))
    power = base.load('west_empirical_polarimetric_admission/study.py')
    held = base.load('west_held_multitaper_line/study.py')
    affinity = base.load('west_split_spectrum_affinity/study.py')
    support = base.load('west_native_pulse_influence/study.py')
    stack = base.load('west_existing_gate_stack/study.py')

    def observe(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        lock = out / FILES[0]
        if not early:
            assert lock.is_file()
        source = base.AFFINITY / FILES[not early]
        cut = cuts['stacked']
        current, _, peak = base.current_candidates(rank, frames, cut, project, data, base.read(source), held, affinity, support)
        old = {d: base.identities(g.mark(before)) for d, (g, before, _) in current.items()}
        assert held.snapshot(rank.engine, {d: g.mark(new) for d, (g, _, new) in current.items()}, cut, n, area, old) == peak
        scenes, coverage = {}, {}
        audited = base.read(POWER / FILES[not early])
        with patch.dict(power.extract.__globals__, {'arm_features': radial_scores}):
            for d, (graph, _, high) in current.items():
                scores, totals = power.extract(rank.engine.audit.ordinary, data, d, high, early)
                roles = base.role_array(graph, high)
                live = np.isfinite(scores).all(axis=1)
                assert totals['measured'] == audited['coverage'][d]['active_common']
                coverage[d] = dict(reads=totals, protected=dict(Counter(roles[~live])),
                                   measured=dict(Counter(roles[live])))
                scenes[d] = (graph, high, scores, graph.mark(high))

        def score(arm=None, t=None, f=None):
            return summarize(base, rank, scenes, cut, n, area, arm, t, f)

        unchanged = score()
        assert unchanged['point'] == peak['point']
        summaries = {arm: {str(t): score(arm, t) for t in THRESHOLDS} for arm in ARMS}
        pooled = dict(frozen=unchanged, coverage=coverage, thresholds=summaries,
                      protocol_sha256=base.digest(HERE / 'PROTOCOL_ZH.md'), prior_sha256=base.digest(source),
                      projection_provenance_sha256=base.digest(power.PROVENANCE), formal_confirmation_scored=False)
        if early:
            choices = {}
            for arm, trials in summaries.items():
                allowable = []
                for t in THRESHOLDS:
                    v = trials[str(t)]
                    if any(p['lost'] or p['gained'] for p in v['identity'].values()):
                        continue
                    overall, before = v['point'], peak['point']
                    change = risk(before['breakdown'], overall['breakdown'])['1.0']['false_alert_reduction']
                    if change >= 0 and overall['fp'] < before['fp']:
                        allowable.append((-change, overall['fp'], t))
                choices[arm] = min(allowable)[-1] if allowable else None
            pooled['late_read_before_lock'] = False
        else:
            choices = base.read(lock)['selection']
            pooled.update(lock_sha256=base.digest(lock), same_removal_fraction={
                str(f): {arm: score(arm, f=f) for arm in ARMS} for f in QUOTAS})
        final = {arm: score(arm, t) for arm, t in choices.items()}
        pooled.update(selection=choices, frozen_outcomes=final)
        rank.engine.save(out / FILES[not early], pooled)
        print(phase, choices, {k: (v['point']['tp'], v['point']['fp']) for k, v in final.items()}, flush=True)

    with TemporaryDirectory(prefix='west_radial_pedestal_anchor_', dir=out) as tmp:
        stage = Path(tmp)
        stack.run(project, data, stage, observer=observe)
        for f in FILES:
            assert (stage / f).read_bytes() == (base.STACK / f).read_bytes(), f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    assert all((HERE / f).exists() == args.verify for f in FILES)
    with TemporaryDirectory(prefix='west_radial_pedestal_', dir=args.data) as tmp:
        output = Path(tmp)
        run(args.project, args.data, output)
        for f in FILES:
            if args.verify:
                assert (output / f).read_bytes() == (HERE / f).read_bytes(), f
            else:
                (output / f).replace(HERE / f)
    if args.verify:
        info = {'byte_exact': {f: sha256((HERE / f).read_bytes()).hexdigest() for f in FILES},
                'formal_confirmation_scored': False}
        (HERE / 'verification.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
