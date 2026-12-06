"""Test a fixed stationary-phase rejection on the published 136/446 West point."""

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
STACK = PUBLIC / 'west_existing_gate_stack'
AFFINITY = PUBLIC / 'west_split_spectrum_affinity'
FILES = ('lock.json', 'results.json')
ARMS = ('stationary', 'offset_minus', 'offset_plus', 'power')
THRESHOLDS = (0., 3., 6., 9., 12.)
DIAGNOSTIC_THRESHOLDS = (3., 6., 9.)
EARLY_UNMEASURED = '20200719'
HANN = np.hanning(32)
FREQUENCIES = np.asarray((0., -.125, .125))
TEMPLATES = np.exp(-2j * np.pi * FREQUENCIES[:, None] * np.arange(32))
GUARD = np.r_[0:5, 12:17]


def measure(crops):
    x = np.asarray(crops, dtype=np.complex128).reshape(-1, 2, 32, 17)
    weighted = x * HANN[None, None, :, None]
    energy = np.sum(abs(x) ** 2 * HANN[None, None, :, None], axis=2)
    amplitude = np.einsum('bhtr,ft->bhfr', weighted, TEMPLATES, optimize=True)
    coherent_power = abs(amplitude) ** 2
    normalized = np.divide(coherent_power, energy[:, :, None, :] * HANN.sum(),
                           out=np.zeros_like(coherent_power), where=energy[:, :, None, :] > 0.)
    # A fixed dimensionless floor keeps a perfectly monochromatic control finite.
    contrasts = 10 * np.log10(np.maximum(normalized[..., 7:10].mean(-1), 1e-12) /
                              np.maximum(np.median(normalized[..., GUARD], axis=-1), 1e-12))
    floor = np.maximum(energy.mean(axis=2) * 1e-12, np.finfo(float).tiny)
    intensity = 10 * np.log10(np.maximum(energy[..., 7:10].mean(-1), floor) /
                              np.maximum(np.median(energy[..., GUARD], axis=-1), floor))
    return np.column_stack((contrasts.min(axis=1), intensity.min(axis=1)))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def identities(rows):
    return {key for _, role, key, _ in rows if role == 'tp'}


def role_array(graph, calls):
    marks = {i: role for _, role, _, i in graph.mark(calls)}
    return np.array([marks[graph.order[tuple(row[1:])]] for row in calls])


def reject(values, threshold, count):
    if count is None:
        return values > threshold if threshold is not None else np.zeros(len(values), dtype=bool)
    seen = np.flatnonzero(np.isfinite(values))
    assert 0 <= count <= len(seen)
    order = seen[np.argsort(-values[seen], kind='stable')]
    chosen = np.zeros(len(values), dtype=bool)
    chosen[order[:count]] = True
    return chosen


def point(rank, physical, reference, cut, n, area, arm=None, threshold=None, *, budget=False, oracle=()):
    marks, delta = {}, {}
    for day, (graph, rows, values, _) in physical.items():
        if oracle:
            roles = role_array(graph, rows)
            drop = np.isfinite(values).all(axis=1) & np.isin(roles, oracle)
            assert all(not graph.neighbors[graph.order[tuple(row[1:])]][0] for row in rows[drop])
        elif arm is None:
            drop = np.zeros(len(rows), dtype=bool)
        else:
            count = int((values[:, 0] > threshold).sum()) if budget else None
            drop = reject(values[:, ARMS.index(arm)], threshold, count)
        marked = graph.mark(rows[~drop])
        before, after = identities(reference[day]), identities(marked)
        delta[day] = dict(removed=int(drop.sum()), lost=len(before - after), gained=len(after - before))
        marks[day] = marked
    q = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, n, area)
    return dict(point=q, identity=delta)


def diagnostics(side, frames):
    result = {}
    old_names, old_pair = side.ARMS, side.paired_diagnostic
    with patch.dict(old_pair.__globals__, {'ARMS': ARMS}):
        for day, (graph, calls, values, swath) in frames.items():
            roles = role_array(graph, calls)
            available = np.isfinite(values).all(axis=1)
            known = available & np.isin(roles, ('tp', 'explicit_nonship'))
            y = roles[known] == 'explicit_nonship'
            result[day] = dict(supported=dict(Counter(roles[available])),
                               unsupported=dict(Counter(roles[~available])),
                               auc_nonship={name: float(side.roc_auc_score(y, values[known, i]))
                                            if y.any() and not y.all() else None
                                            for i, name in enumerate(ARMS)},
                               matched_pairs=old_pair(roles, calls[:, 0], values, swath, available))
    assert side.ARMS == old_names
    return result


def current_candidates(rank, frames, cutoff, project, data, archive_receipt, held, affinity, support):
    result = {}
    original = archive_receipt['base']['point']
    expected = archive_receipt['effective']['aligned']
    lock_threshold = archive_receipt['selection']['aligned']
    assert lock_threshold == -.20
    parent = runpy.run_path(str(held.PARENT / 'study.py'))
    compact = runpy.run_path(str(held.COMPACT / 'study.py'))
    with patch.dict(held.measure.__globals__, {'line_views': affinity.spectral_views, 'ARMS': affinity.ARMS}):
        for day, (graph, values, flags) in frames.items():
            scored = values['stacked']
            high = scored[(scored[:, 0] >= cutoff) & ~flags['either']]
            score, real, finite = held.measure(parent, compact, support.reader(), rank, project, data, day, high)
            roles = role_array(graph, high)
            report = {}
            for i, width in enumerate(held.WIDTHS):
                measured = real[:, i] & ~real[:, :i].any(axis=1)
                used = finite[:, i] & ~finite[:, :i].any(axis=1)
                report.update({str(width): (dict(Counter(roles[measured])), dict(Counter(roles[used])))})
                want = archive_receipt['by_day'][day]['windows'][str(width)]
                assert report[str(width)] == (want['physical'], want['valid'])
            active = high[~(score[:, 0] < lock_threshold)]
            result[day] = (graph, high, active)
    return result, original, expected


def run(project, data, out):
    side = load('west_static_sideband_handedness/study.py')
    archive = load('west_native_slant_crosslook_gate/study.py')
    ext = load('west_native_window_transfer/extract.py')
    held = load('west_held_multitaper_line/study.py')
    affinity = load('west_split_spectrum_affinity/study.py')
    support = load('west_native_pulse_influence/study.py')
    api, reader = side.bind_reader(ext, project)
    stack = load('west_existing_gate_stack/study.py')

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        locked = out / FILES[0]
        if not early:
            assert locked.is_file()
        upstream_file = AFFINITY / FILES[not early]
        upstream = read(upstream_file)
        cut = cuts['stacked']
        batches, core, peak = current_candidates(rank, frames, cut, project, data, upstream, held, affinity, support)
        initial = {day: graph.mark(rows) for day, (graph, rows, _) in batches.items()}
        baseline = {day: graph.mark(actual) for day, (graph, _, actual) in batches.items()}
        assert held.snapshot(rank.engine, initial, cut, n, area,
                             {day: identities(rows) for day, rows in initial.items()})['point'] == core
        assert held.snapshot(rank.engine, baseline, cut, n, area,
                             {day: identities(rows) for day, rows in initial.items()}) == peak

        views = {day: archive.clusters(ext, reader, rank, project, data, day, actual, api)
                 for day, (_, _, actual) in batches.items() if day != EARLY_UNMEASURED}
        for view in views.values():
            view.swath = np.zeros(len(view.values), dtype=int)
        with patch.dict(side.retain.__globals__, {'measure': measure}), patch.dict(
                archive.stream.__globals__, {'retain': side.retain}):
            receipt = archive.stream(reader, ext, project, views, api, tuple(views))
        for view in views.values():
            assert np.array_equal(view.observed, np.isfinite(view.values).all(1))
        physical = {day: (graph, rows, views[day].values, views[day].swath) if day in views else
                    (graph, rows, np.full((len(rows), len(ARMS)), np.nan), np.zeros(len(rows), dtype=int))
                    for day, (graph, _, rows) in batches.items()}

        def eval_arm(arm=None, threshold=None, **options):
            return point(rank, physical, baseline, cut, n, area, arm, threshold, **options)

        frozen = eval_arm()
        assert frozen['point'] == peak['point']
        starting = frozen['point']['breakdown'].get('explicit_nonship', 0)
        report = dict(frozen=frozen, fixed_threshold=cut, protocol_sha256=digest(HERE / 'PROTOCOL_ZH.md'),
                      inherited_receipt_sha256=digest(upstream_file), native_reads=receipt,
                      support=diagnostics(side, physical), formal_confirmation_scored=False)
        thresholds = {arm: {str(t): eval_arm(arm, t) for t in THRESHOLDS} for arm in ARMS}
        if early:
            selected = {}
            for arm, trials in thresholds.items():
                qualified = [t for t in THRESHOLDS if trials[str(t)]['point']['fp'] < frozen['point']['fp']
                             and trials[str(t)]['point']['breakdown'].get('explicit_nonship', 0) < starting
                             and all(v['lost'] == 0 for v in trials[str(t)]['identity'].values())]
                selected[arm] = min(qualified, key=lambda t: (
                    trials[str(t)]['point']['breakdown'].get('explicit_nonship', 0),
                    trials[str(t)]['point']['fp'], -t), default=None)
            report.update(selected=selected, controls=thresholds, late_read_before_lock=False)
        else:
            selected = read(locked)['selected']
            controls = {str(t): {arm: eval_arm(arm, t, budget=True) for arm in ARMS}
                        for t in DIAGNOSTIC_THRESHOLDS}
            nonship = eval_arm(oracle=('explicit_nonship',))
            wide = eval_arm(oracle=('explicit_nonship', 'unmatched'))
            assert all(v['lost'] == v['gained'] == 0 for arm in (nonship, wide) for v in arm['identity'].values())
            report.update(lock_sha256=digest(locked), selected=selected, controls=thresholds,
                          matched_rejection_count=controls, ideal_nonship=nonship, ideal_all_covered=wide)
        outcomes = {arm: eval_arm(arm, threshold) for arm, threshold in selected.items()}
        report['frozen_outcomes'] = outcomes
        rank.engine.save(out / FILES[not early], report)
        print(phase, selected, {a: (v['point']['tp'], v['point']['fp']) for a, v in outcomes.items()}, flush=True)

    with TemporaryDirectory(prefix='west_stationary_inherited_', dir=out) as scratch:
        stack.run(project, data, Path(scratch), observer=observer)
        for name in FILES:
            assert (Path(scratch) / name).read_bytes() == (STACK / name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    assert all((HERE / name).exists() == args.verify for name in FILES)
    with TemporaryDirectory(prefix='west_stationary_center_', dir=args.data) as scratch:
        out = Path(scratch)
        run(args.project, args.data, out)
        for name in FILES:
            if args.verify:
                assert (out / name).read_bytes() == (HERE / name).read_bytes(), name
            else:
                (out / name).replace(HERE / name)
    if args.verify:
        report = dict(byte_exact={name: digest(HERE / name) for name in FILES}, formal_confirmation_scored=False)
        (HERE / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
