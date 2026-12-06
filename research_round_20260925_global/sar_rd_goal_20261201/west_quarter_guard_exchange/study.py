"""Test a locally observed guard excursion against equal-size omitted blocks."""

import argparse
from collections import Counter
from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / 'west_stationary_center_coherence'
FILES = ('lock.json', 'results.json')
ARMS = ('guard_block', 'earlier_block', 'later_block', 'full_only')
LIMITS = (0., 1., 2., 3., 6., 9.)
FULL_LIMITS = (-3., 0., 1., 2., 3., 6.)
MATCHED = (1., 3., 6.)
GUARD = np.r_[0:5, 12:17]
FOCUS_NEIGHBORS = [7, 9]
BLOCKS = np.arange(64).reshape(4, 16)
SPECTRA = np.exp(-2j * np.pi * np.arange(128)[None, None, :] * BLOCKS[:, :, None] / 128.)


def contrast(power):
    signal = power[..., 8]
    guard = np.median(power[..., GUARD], axis=-1)
    return 10 * (np.log10(np.maximum(signal, 1e-12)) - np.log10(np.maximum(guard, 1e-12)))


def measure(samples):
    x = np.asarray(samples, dtype=np.complex128).reshape(-1, 4, 16, 17)
    mass = (abs(x) ** 2).sum(axis=2)
    energy = mass.sum(axis=1)
    remaining = energy[:, None, :] - mass
    usable = ((remaining[..., 8] > 0.).all(axis=1) &
              (remaining[..., FOCUS_NEIGHBORS].sum(axis=2) > 0.).all(axis=1) &
              (remaining[..., GUARD].sum(axis=2) > 0.).all(axis=1))
    output = np.full((len(x), len(ARMS)), np.nan)
    if not usable.any():
        return output
    x, mass, energy, remaining = x[usable], mass[usable], energy[usable], remaining[usable]
    relative = mass[..., GUARD] / np.maximum(np.median(mass[..., GUARD], axis=1, keepdims=True), 1e-300)
    block = np.median(relative, axis=2).argmax(axis=1)
    spectrum = np.einsum('bptr,ptf->bpfr', x, SPECTRA, optimize=True)
    total = spectrum.sum(axis=1)
    after = total[:, None] - spectrum
    freq = abs(after[..., FOCUS_NEIGHBORS]) ** 2
    peaks = freq.mean(axis=-1).argmax(axis=2)
    ix = np.arange(len(after))[:, None]
    retained = after[ix, np.arange(4)[None, :], peaks]
    all_at_peak = total[ix, peaks]
    all_x = abs(all_at_peak) ** 2 / np.maximum(64 * energy[:, None, :], 1e-300)
    retained_x = abs(retained) ** 2 / np.maximum(48 * remaining, 1e-300)
    loss = contrast(all_x) - contrast(retained_x)
    full_peak = (abs(total[..., FOCUS_NEIGHBORS]) ** 2).mean(axis=-1).argmax(axis=1)
    full = abs(total[np.arange(len(total)), full_peak]) ** 2 / np.maximum(64 * energy, 1e-300)
    output[usable] = np.column_stack((loss[ix, (block[:, None] + [0, -1, 1]) % 4], -contrast(full)))
    return output


def thresholds(arm):
    return tuple(-t for t in FULL_LIMITS) if arm == 'full_only' else LIMITS


def score(base, rank, state, previous, cut, n, area, arm=None, threshold=None, equal=False):
    marks, report = {}, {}
    for day, (graph, calls, values) in state.items():
        if arm is None or threshold is None:
            drop = np.zeros(len(calls), dtype=bool)
        else:
            value = values[:, ARMS.index(arm)]
            if equal:
                available = np.flatnonzero(np.isfinite(value))
                quantity = int((values[:, 0] > threshold).sum())
                stable_priority = available[np.argsort(-value[available], kind='stable')]
                drop = np.zeros(len(calls), dtype=bool)
                drop[stable_priority[:quantity]] = True
            else:
                drop = value > threshold
        judged = graph.mark(calls[~drop])
        originals = previous[day]
        before, after = base.identities(originals), base.identities(judged)
        removed = {graph.order[tuple(row[1:])] for row in calls[drop]}
        report[day] = dict(lost=len(before - after), gained=len(after - before), rejected=len(removed),
                           rejected_roles=dict(Counter(role for _, role, _, i in originals if i in removed)))
        marks[day] = judged
    result = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, n, area)
    return dict(point=result, identity=report)


def run(project, data, output):
    base = SimpleNamespace(**runpy.run_path(str(BASE / 'study.py')))
    held = base.load('west_held_multitaper_line/study.py')
    affinity = base.load('west_split_spectrum_affinity/study.py')
    support = base.load('west_native_pulse_influence/study.py')
    side = base.load('west_static_sideband_handedness/study.py')
    archive = base.load('west_native_slant_crosslook_gate/study.py')
    ext = base.load('west_native_window_transfer/extract.py')
    api, reader = side.bind_reader(ext, project)
    stack = base.load('west_existing_gate_stack/study.py')

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        lock = output / FILES[0]
        if not early:
            assert lock.is_file()
        upstream = base.AFFINITY / FILES[not early]
        cut = cuts['stacked']
        measured, _, ref = base.current_candidates(rank, frames, cut, project, data, base.read(upstream), held, affinity, support)
        historical = {d: g.mark(new) for d, (g, _, new) in measured.items()}
        old = {d: base.identities(g.mark(prior)) for d, (g, prior, _) in measured.items()}
        assert held.snapshot(rank.engine, historical, cut, n, area, old) == ref
        requests = {d: archive.clusters(ext, reader, rank, project, data, d, new, api)
                    for d, (g, prior, new) in measured.items() if d != base.EARLY_UNMEASURED}
        for request in requests.values():
            request.swath = np.zeros(len(request.values), dtype=int)

        def adapt(samples):
            estimate = measure(samples)
            # Keep geometrically valid roles even if empty target/guard energy blocks an arm.
            return np.where(np.isfinite(estimate), estimate, np.finfo(float).max)

        with patch.dict(side.retain.__globals__, {'measure': adapt}), patch.dict(
                archive.stream.__globals__, {'retain': side.retain}):
            reads = archive.stream(reader, ext, project, requests, api, tuple(requests))
        state, descriptions = {}, {}
        for d, (g, _, high) in measured.items():
            value = requests[d].values if d in requests else np.full((len(high), len(ARMS)), np.nan)
            geom = np.isfinite(value).all(axis=1)
            value[value == np.finfo(float).max] = np.nan
            usable = np.isfinite(value).all(axis=1)
            assert all(np.array_equal(np.isfinite(col), usable) for col in value.T)
            kinds = base.role_array(g, high)
            role = lambda mask: dict(Counter(kinds[mask]))
            known = usable & np.isin(kinds, ('tp', 'explicit_nonship'))
            y = kinds[known] == 'explicit_nonship'
            descriptions[d] = dict(total=len(high), geometric=role(geom), common=role(usable),
                                   fallback=role(~usable), auc_nonship={
                                       arm: float(side.roc_auc_score(y, value[known, i])) if y.any() and not y.all() else None
                                       for i, arm in enumerate(ARMS)})
            state[d] = (g, high, value)

        def assess(arm=None, t=None, equal=False):
            return score(base, rank, state, historical, cut, n, area, arm, t, equal)

        frozen = assess()
        assert frozen['point'] == ref['point']
        options = {arm: {str(t): assess(arm, t) for t in thresholds(arm)} for arm in ARMS}
        info = dict(frozen=frozen, support=descriptions, protocol_sha256=base.digest(HERE / 'PROTOCOL_ZH.md'),
                    inherited_sha256=base.digest(upstream), real_reads=reads, options=options,
                    formal_confirmation_scored=False)
        if early:
            selection = {}
            start = frozen['point']['breakdown']['explicit_nonship']
            for arm, candidates in options.items():
                valid = [t for t in thresholds(arm) if candidates[str(t)]['point']['fp'] < frozen['point']['fp']
                         and candidates[str(t)]['point']['breakdown'].get('explicit_nonship', 0) < start
                         and not any(x['lost'] or x['gained'] for x in candidates[str(t)]['identity'].values())]
                selection[arm] = min(valid, key=lambda t: (candidates[str(t)]['point']['breakdown'].get('explicit_nonship', 0),
                                     candidates[str(t)]['point']['fp'], -t), default=None)
            info['late_read_before_lock'] = False
        else:
            selection = base.read(lock)['selection']
            info.update(lock_sha256=base.digest(lock), same_removal_count={str(t): {
                a: assess(a, t, equal=True) for a in ARMS} for t in MATCHED})
        active = {a: assess(a, t) for a, t in selection.items()}
        info.update(selection=selection, frozen_outcomes=active)
        rank.engine.save(output / FILES[not early], info)
        print(phase, selection, {a: (p['point']['tp'], p['point']['fp']) for a, p in active.items()}, flush=True)

    with TemporaryDirectory(prefix='west_quarter_exchange_stage_', dir=output) as scratch:
        stage = Path(scratch)
        stack.run(project, data, stage, observer=observer)
        for f in FILES:
            assert (stage / f).read_bytes() == (base.STACK / f).read_bytes(), f


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('project', type=Path)
    arg.add_argument('data', type=Path)
    arg.add_argument('--verify', action='store_true')
    opts = arg.parse_args()
    assert all((HERE / f).exists() == opts.verify for f in FILES)
    with TemporaryDirectory(prefix='west_quarter_exchange_', dir=opts.data) as tmp:
        out = Path(tmp)
        run(opts.project, opts.data, out)
        for f in FILES:
            if opts.verify:
                assert (out / f).read_bytes() == (HERE / f).read_bytes(), f
            else:
                (out / f).replace(HERE / f)
    if opts.verify:
        digest = SimpleNamespace(**runpy.run_path(str(BASE / 'study.py'))).digest
        verified = dict(byte_exact={f: digest(HERE / f) for f in FILES}, formal_confirmation_scored=False)
        (HERE / 'verification.json').write_text(json.dumps(verified, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
