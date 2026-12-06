"""Validate complementary zero and cross-held Doppler support at a fixed RD point."""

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
FILES = ('lock.json', 'results.json')
ARMS = ('dual', 'offset_minus', 'offset_plus', 'power', 'zero')
THRESHOLDS = (-3., 0., 3., 6., 9.)
DIAGNOSTICS = (0., 3., 6.)
HANN = np.hanning(32)
FFT = 128
FREQ = np.fft.fftfreq(FFT)
NEAR = abs(FREQ) <= 1 / 32
AWAY = abs(FREQ) >= 1 / 16
GUARDS = np.r_[0:5, 12:17]
MIN_PEAK_SHARE = .01
FLOOR = -120.


def local_contrast(power):
    floor = np.maximum(power.mean(axis=-1) * 1e-12, np.finfo(float).tiny)
    center = power[..., 7:10].mean(axis=-1)
    guard = np.median(power[..., GUARDS], axis=-1)
    return 10 * (np.log10(np.maximum(center, floor)) - np.log10(np.maximum(guard, floor)))


def measure(crops):
    wave = np.asarray(crops, dtype=np.complex128).reshape(-1, 2, 32, 17)
    weighted = wave * HANN[None, None, :, None]
    power = abs(np.fft.fft(weighted, n=FFT, axis=2)) ** 2
    widths = power + np.roll(power, -1, axis=2) + np.roll(power, 1, axis=2)
    nearby = local_contrast(power[:, :, NEAR, :].sum(axis=2)).min(axis=1)
    broad = local_contrast(power.sum(axis=2)).min(axis=1)
    ratio = local_contrast(widths)
    center = power[..., 7:10].sum(axis=-1)
    total = center.sum(axis=2, keepdims=True)
    neighborhood = center + np.roll(center, -1, axis=2) + np.roll(center, 1, axis=2)
    shares = np.divide(neighborhood, total, out=np.zeros_like(neighborhood), where=total > 0.)
    rankings = np.where(AWAY & (shares >= MIN_PEAK_SHARE), ratio, -np.inf)
    bins = rankings.argmax(axis=2)
    admitted = np.isfinite(rankings).any(axis=2)
    index = np.arange(len(power))[:, None]
    half = np.array([0, 1])
    protection = []
    for offset in (0, -32, 32):
        # Peak selection is frozen in one half. Both paths inspect the other.
        opposite = (bins + offset) % FFT
        check = admitted & (shares[index, 1 - half, opposite] >= MIN_PEAK_SHARE)
        observed = ratio[index, 1 - half, opposite]
        protection.append(np.where(check, observed, FLOOR).min(axis=1))
    combined = np.maximum(np.column_stack(protection), nearby[:, None])
    return np.column_stack((combined, broad, nearby, protection[0]))


def low_priority(values, threshold, count):
    if count is None:
        return values < threshold if threshold is not None else np.zeros(len(values), dtype=bool)
    seen = np.flatnonzero(np.isfinite(values))
    assert 0 <= count <= len(seen)
    order = seen[np.argsort(values[seen], kind='stable')]
    chosen = np.zeros(len(values), dtype=bool)
    chosen[order[:count]] = True
    return chosen


def summarize(base, rank, physical, identities, cut, n, area, arm=None, threshold=None, equal=False):
    marks, delta = {}, {}
    for day, (graph, rows, values, _) in physical.items():
        if arm is None:
            drop = np.zeros(len(rows), dtype=bool)
        else:
            count = int((values[:, 0] < threshold).sum()) if equal else None
            drop = low_priority(values[:, ARMS.index(arm)], threshold, count)
        marked = graph.mark(rows[~drop])
        before, after = identities[day], base.identities(marked)
        delta[day] = dict(removed=int(drop.sum()), lost=len(before - after), gained=len(after - before))
        marks[day] = marked
    q = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, n, area)
    return dict(point=q, identity=delta)


def lane_breakdown(base, side, frames):
    records = {}
    for day, (graph, calls, values, _) in frames.items():
        roles = base.role_array(graph, calls)
        use = np.isfinite(values).all(axis=1)
        known = use & np.isin(roles, ('tp', 'explicit_nonship'))
        labels = roles[known] == 'tp'
        measures = {}
        for arm, i in zip(ARMS, range(len(ARMS)), strict=True):
            measures[arm] = (float(side.roc_auc_score(labels, values[known, i]))
                             if labels.any() and not labels.all() else None)
        count = lambda mask: dict(sorted(Counter(roles[mask]).items()))
        options = {}
        for t in DIAGNOSTICS:
            zero, off = values[:, 4] >= t, values[:, 5] >= t
            options[str(t)] = dict(zero_only=count(use & zero & ~off), off_only=count(use & ~zero & off),
                                   both=count(use & zero & off), neither=count(use & ~zero & ~off))
        records[day] = dict(common_support=count(use), unsupported=count(~use), auc_ship=measures,
                            lane_roles=options)
    return records


def run(project, data, dest):
    base = SimpleNamespace(**runpy.run_path(str(BASE / 'study.py')))
    side = base.load('west_static_sideband_handedness/study.py')
    archive = base.load('west_native_slant_crosslook_gate/study.py')
    ext = base.load('west_native_window_transfer/extract.py')
    held = base.load('west_held_multitaper_line/study.py')
    affinity = base.load('west_split_spectrum_affinity/study.py')
    support = base.load('west_native_pulse_influence/study.py')
    api, reader = side.bind_reader(ext, project)
    stack = base.load('west_existing_gate_stack/study.py')

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        lock_path = dest / FILES[0]
        if not early:
            assert lock_path.is_file()
        source = base.read(base.AFFINITY / FILES[not early])
        cut = cuts['stacked']
        batches, old, peak = base.current_candidates(rank, frames, cut, project, data, source, held, affinity, support)
        initial = {d: graph.mark(rows) for d, (graph, rows, _) in batches.items()}
        baseline = {d: graph.mark(rows) for d, (graph, _, rows) in batches.items()}
        old_ids = {d: base.identities(rows) for d, rows in initial.items()}
        assert held.snapshot(rank.engine, initial, cut, n, area, old_ids)['point'] == old
        assert held.snapshot(rank.engine, baseline, cut, n, area, old_ids) == peak
        keep_ids = {d: base.identities(rows) for d, rows in baseline.items()}
        views = {d: archive.clusters(ext, reader, rank, project, data, d, rows, api)
                 for d, (_, _, rows) in batches.items() if d != base.EARLY_UNMEASURED}
        for day, v in views.items():
            v.swath = np.zeros(len(v.values), dtype=int)
            v.values = np.full((len(v.values), 6), np.nan)
        with patch.dict(side.retain.__globals__, {'measure': measure}), patch.dict(
                archive.stream.__globals__, {'retain': side.retain}):
            receipt = archive.stream(reader, ext, project, views, api, tuple(views))
        physical = {}
        for d, (graph, _, rows) in batches.items():
            if d in views:
                v = views[d]
                assert np.array_equal(v.observed, np.isfinite(v.values).all(axis=1))
                physical[d] = (graph, rows, v.values, v.swath)
            else:
                physical[d] = (graph, rows, np.full((len(rows), 6), np.nan), None)
        recorded_path = BASE / FILES[not early]
        recorded = base.read(recorded_path)
        report = lane_breakdown(base, side, physical)
        for d, v in report.items():
            assert v['common_support'] == recorded['support'][d]['supported']

        def score(arm=None, threshold=None, equal=False):
            return summarize(base, rank, physical, keep_ids, cut, n, area, arm, threshold, equal)

        base_point = score()
        assert base_point == recorded['frozen']
        tested = {arm: {str(t): score(arm, t) for t in THRESHOLDS} for arm in ARMS}
        run_receipt = dict(frozen=base_point, trials=tested, support=report, native_reads=receipt,
                           protocol_sha256=base.digest(HERE / 'PROTOCOL_ZH.md'),
                           upstream_sha256=base.digest(recorded_path), formal_confirmation_scored=False)
        if early:
            selected = {}
            start = base_point['point']['breakdown']['explicit_nonship']
            for arm, cases in tested.items():
                allowed = [t for t in THRESHOLDS if cases[str(t)]['point']['fp'] < base_point['point']['fp']
                           and cases[str(t)]['point']['breakdown'].get('explicit_nonship', 0) < start
                           and not any(v['lost'] for v in cases[str(t)]['identity'].values())]
                selected[arm] = min(allowed, key=lambda t: (
                    cases[str(t)]['point']['breakdown'].get('explicit_nonship', 0),
                    cases[str(t)]['point']['fp'], t), default=None)
            run_receipt['late_read_before_lock'] = False
        else:
            selected = base.read(lock_path)['selected']
            run_receipt.update(lock_sha256=base.digest(lock_path), same_rejection_count={
                str(t): {arm: score(arm, t, equal=True) for arm in ARMS} for t in DIAGNOSTICS})
        final = {arm: score(arm, t) for arm, t in selected.items()}
        run_receipt.update(selected=selected, frozen_outcomes=final)
        rank.engine.save(dest / FILES[not early], run_receipt)
        print(phase, selected, {arm: (v['point']['tp'], v['point']['fp']) for arm, v in final.items()}, flush=True)

    with TemporaryDirectory(prefix='west_dual_lane_anchor_', dir=dest) as scratch:
        scratch = Path(scratch)
        stack.run(project, data, scratch, observer=observer)
        for name in FILES:
            assert (scratch / name).read_bytes() == (base.STACK / name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    assert all((HERE / name).exists() == args.verify for name in FILES)
    with TemporaryDirectory(prefix='west_dual_lane_prominence_', dir=args.data) as scratch:
        dest = Path(scratch)
        run(args.project, args.data, dest)
        for name in FILES:
            if args.verify:
                assert (dest / name).read_bytes() == (HERE / name).read_bytes(), name
            else:
                (dest / name).replace(HERE / name)
    if args.verify:
        report = dict(byte_exact={name: sha256((HERE / name).read_bytes()).hexdigest() for name in FILES},
                      formal_confirmation_scored=False)
        (HERE / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
