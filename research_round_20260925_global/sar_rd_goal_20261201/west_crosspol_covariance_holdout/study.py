"""Measure held-out polarimetric whitening on the fixed West pure-RD point."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / 'west_stationary_center_coherence'
FILES = ('lock.json', 'results.json')
ARMS = ('joint', 'diagonal', 'offset_minus', 'offset_plus')
SHIFTS = (0, None, -7, 7)
THRESHOLDS = (-3., -1., 0., 1., 3., 6.)
DIAGNOSTICS = (-1., 0., 1., 3.)
GUARD = np.r_[0:5, 12:17]


def measure(crops):
    x = np.asarray(crops, dtype=np.complex128).reshape(-1, 2, 32, 17, 2)
    guard = x[:, :, :, GUARD, :]
    power = np.mean(abs(guard) ** 2, axis=(2, 3))
    ready = (power > 0.).all(axis=(1, 2)) & (abs(x[..., 7:10, :]) ** 2).sum(axis=(2, 3)).all(axis=(1, 2))
    output = np.full((len(x), 5), np.nan)
    guard = guard[ready]
    scale = np.sqrt(power[ready])
    held = x[ready, ::-1] / scale[:, :, None, None, :]
    normal = guard / scale[:, :, None, None, :]
    first, second = normal[..., 0], normal[..., 1]
    held_first, held_second = held[..., 0], held[..., 1]
    coherences = []
    for col, shift in enumerate(SHIFTS):
        if shift is None:
            coherence = np.zeros((len(normal), 2), dtype=complex)
        else:
            moved = np.roll(second, shift, axis=2)
            coherence = (first * moved.conj()).mean(axis=(2, 3))
        coherences.append(coherence)
        weight = .75 * coherence[..., None, None]
        residual = (abs(held_first) ** 2 + abs(held_second) ** 2
                    - 2 * np.real(held_first.conj() * weight * held_second))
        residual /= 1. - abs(weight) ** 2
        per_column = residual.mean(axis=2)
        signal = per_column[..., 7:10].mean(axis=2)
        background = np.median(per_column[..., GUARD], axis=2)
        output[ready, col] = (10 * (np.log10(np.maximum(signal, 1e-12))
                                    - np.log10(np.maximum(background, 1e-12)))).min(axis=1)
    output[ready, -1] = abs(coherences[0]).min(axis=1)
    return output


def snapshots(reader, ext, project, view, chart, swath, raw, api):
    header = ext.source_header(project, chart, view.product, swath)
    annotations = project / 'engineering_local' / 'safe_annotations'
    ext.ordinary(annotations / view.product / f'IW{swath}.xml')
    parameters = api[8](header, annotations, len(raw))
    geo = parameters[0]
    corners = np.column_stack(view.mapper(geo.longitudes, geo.latitudes))
    centre_xy = corners.mean(axis=0)
    radius = np.linalg.norm(corners - centre_xy, axis=1).max() + 100.
    ids = np.asarray(view.tree.query_ball_point(centre_xy, radius), dtype=int)
    row, col = api[6](geo, view.lat[ids], view.lon[ids])
    inside = (row >= 0.) & (row <= 511.) & (col >= 0.) & (col <= 511.)
    ids, row, col = ids[inside], row[inside], col[inside]
    if not len(ids):
        return {}
    center = np.rint(geo.pulse(row) + .5).astype(int)
    x = np.rint(api[7](parameters, center - .5, row, col)[0]).astype(int)
    _, _, _, _, supported = reader.window_parts(geo, center, x, 64, 17)
    margin = np.minimum.reduce((row, 511 - row, center - 32, len(raw) - center - 32,
                                x - 8, 503 - x))
    pocket = {}
    accepted = np.flatnonzero(supported)
    for start in range(0, len(accepted), 48):
        ix = accepted[start:start + 48]
        t = center[ix, None] + np.arange(-32, 32)
        columns = col[ix, None] + np.arange(-8, 9)
        location = api[7](parameters, t[:, :, None], row[ix, None, None], columns[:, None, :])[0]
        safe = (np.isfinite(location) & (location >= 0.) & (location < 511.)).all(axis=(1, 2))
        ix, t, columns, location = ix[safe], t[safe], columns[safe], location[safe]
        lower = location.astype(int)
        safe = (geo.valid(t[:, :, None], lower) & geo.valid(t[:, :, None], lower + 1)).all(axis=(1, 2))
        ix, t, columns, location, lower = ix[safe], t[safe], columns[safe], location[safe], lower[safe]
        if not len(ix):
            continue
        fraction = location - lower
        observed = (1. - fraction) * raw[t[:, :, None], lower] + fraction * raw[t[:, :, None], lower + 1]
        midpoint = center[ix] - .5
        _, frequency, chirp = api[7](parameters, midpoint[:, None], row[ix, None], columns)
        lag = t[:, :, None] - midpoint[:, None, None]
        corrected = observed * np.exp(-2j * np.pi * lag * (frequency[:, None, :] + .5 * chirp[:, None, :] * lag))
        valid = np.isfinite(corrected).all(axis=(1, 2)) & (abs(corrected).reshape(-1, 2, 32, 17) > 0.).any(axis=(2, 3)).all(axis=1)
        for i, waveform in zip(ix[valid], corrected[valid], strict=True):
            pocket[int(ids[i])] = (float(margin[i]), waveform)
    return pocket


def read_paired(reader, ext, project, views, api):
    chunk, snapshot, zstandard = api[-3:]
    root = ext.ordinary(project / 'intake_local/range_cache/train/range_compressed_rescaled')
    total = int(ext.ordinary(root / 'length.txt').read_text())
    for i in range((total + chunk - 1) // chunk):
        ext.ordinary(root / f'{i:05d}.bin')
    source = snapshot(root)
    assert source.total == source.limit
    pending, seen = {}, set()
    expected = 2 * sum(len(v.request) for v in views.values())
    count_bytes = 0
    channel_support = {d: {p: np.zeros(len(v.values), dtype=bool) for p in ('vv', 'vh')}
                       for d, v in views.items()}
    with zstandard.ZstdDecompressor().stream_reader(source, closefd=False) as stream, \
            tarfile.open(fileobj=stream, mode='r|', bufsize=2**20) as archive:
        for member in archive:
            matched = ext.MEMBER.fullmatch(Path(member.name).name)
            if not matched:
                continue
            _, pol, day, swath, raw_id = matched.groups()
            chart = int(raw_id)
            if day not in views or chart not in views[day].request:
                continue
            key = (day, chart, pol)
            assert key not in seen and member.isfile() and 0 < member.size < 16_000_000
            carried = archive.extractfile(member).read()
            count_bytes += len(carried)
            raw = np.load(BytesIO(carried), allow_pickle=False)
            assert raw.dtype == np.complex64 and raw.ndim == 2 and raw.shape[1] == 512 and np.isfinite(raw).all()
            view = views[day]
            data = snapshots(reader, ext, project, view, chart, swath, raw, api)
            channel_support[day][pol][list(data)] = True
            same_chart = (day, chart)
            other = pending.pop(same_chart, None)
            if other is None:
                pending[same_chart] = (pol, swath, raw.shape, data)
            else:
                prior_pol, prior_swath, shape, prior = other
                assert prior_pol != pol and prior_swath == swath and shape == raw.shape
                if pol == 'vh':
                    vv, vh = prior, data
                else:
                    vv, vh = data, prior
                common = sorted(vv.keys() & vh.keys())
                chosen = [i for i in common if vv[i][0] > view.room[i]
                          or (vv[i][0] == view.room[i] and chart < view.owner[i])]
                if chosen:
                    assert all(vv[i][0] == vh[i][0] for i in chosen)
                    wave = np.asarray([np.stack((vv[i][1], vh[i][1]), axis=-1) for i in chosen])
                    scores = measure(wave)
                    for i, value in zip(chosen, scores, strict=True):
                        if np.isfinite(value).all():
                            view.room[i], view.owner[i], view.values[i] = vv[i][0], chart, value
            seen.add(key)
            if len(seen) == expected:
                break
    assert not pending and len(seen) == expected
    return channel_support, dict(member_count=len(seen), member_bytes=count_bytes,
                                 sequential_compressed_scan_bytes=source.offset, new_waveform_files=0)


def reject(values, threshold, count=None):
    if count is None:
        return values < threshold if threshold is not None else np.zeros(len(values), dtype=bool)
    seen = np.flatnonzero(np.isfinite(values))
    order = seen[np.argsort(values[seen], kind='stable')]
    chosen = np.zeros(len(values), dtype=bool)
    chosen[order[:count]] = True
    assert int(chosen.sum()) == count
    return chosen


def point(base, rank, physical, before, cut, n, area, arm=None, threshold=None, *, equal=False):
    marks, change = {}, {}
    for day, (graph, high, values) in physical.items():
        count = int((values[:, 0] < threshold).sum()) if equal else None
        take = (np.zeros(len(high), dtype=bool) if arm is None else reject(values[:, ARMS.index(arm)], threshold, count))
        rows = graph.mark(high[~take])
        original, after = before[day], base.identities(rows)
        marks[day] = rows
        change[day] = dict(removed=int(take.sum()), lost=len(original - after), gained=len(after - original))
    rank_value = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, n, area)
    return dict(point=rank_value, identity=change)


def diagnostics(base, side, physical, channels):
    result = {}
    for day, (graph, calls, values) in physical.items():
        roles = base.role_array(graph, calls)
        support = np.isfinite(values).all(axis=1)
        known = support & np.isin(roles, ('tp', 'explicit_nonship'))
        truth = roles[known] == 'tp'
        by_arm = {arm: float(side.roc_auc_score(truth, values[known, i])) if truth.any() and not truth.all() else None
                  for i, arm in enumerate(ARMS)}
        medians = {name: float(np.median(values[support & (roles == name), 4]))
                   for name in sorted(set(roles[support]))}
        count = lambda mask: dict(Counter(roles[mask]))
        result[day] = dict(total=len(calls), supported=count(support), unsupported=count(~support),
                           each_channel={key: count(mask) for key, mask in channels.get(day, {}).items()},
                           auc_ship=by_arm, minimum_half_correlation_median=medians)
    return result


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

    def observe(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        lock = output / FILES[0]
        if not early:
            assert lock.is_file()
        receipt = base.AFFINITY / FILES[not early]
        cut = cuts['stacked']
        current, _, expected = base.current_candidates(rank, frames, cut, project, data, base.read(receipt), held, affinity, support)
        models = {d: archive.clusters(ext, reader, rank, project, data, d, new, api)
                  for d, (_, _, new) in current.items() if d != base.EARLY_UNMEASURED}
        for view in models.values():
            view.values = np.full((len(view.values), 5), np.nan)
        channels, reads = read_paired(reader, ext, project, models, api)
        physical = {d: (g, new, models[d].values if d in models else np.full((len(new), 5), np.nan))
                    for d, (g, _, new) in current.items()}
        ship_ids = {d: base.identities(g.mark(new)) for d, (g, _, new) in current.items()}
        old = {d: base.identities(g.mark(old)) for d, (g, old, _) in current.items()}
        assert held.snapshot(rank.engine, {d: g.mark(new) for d, (g, _, new) in current.items()},
                             cut, n, area, old) == expected

        def score(arm=None, t=None, **kwargs):
            return point(base, rank, physical, ship_ids, cut, n, area, arm, t, **kwargs)

        frozen = score()
        original_nonship = frozen['point']['breakdown']['explicit_nonship']
        trials = {arm: {str(t): score(arm, t) for t in THRESHOLDS} for arm in ARMS}
        summary = dict(frozen=frozen, trials=trials, support=diagnostics(base, side, physical, channels),
                       protocol_sha256=base.digest(HERE / 'PROTOCOL_ZH.md'), upstream_sha256=base.digest(receipt),
                       paired_reads=reads, formal_confirmation_scored=False)
        if early:
            choices = {}
            for arm, tests in trials.items():
                possible = [t for t in THRESHOLDS if
                            tests[str(t)]['point']['fp'] < frozen['point']['fp'] and
                            tests[str(t)]['point']['breakdown'].get('explicit_nonship', 0) < original_nonship and
                            not any(c['lost'] for c in tests[str(t)]['identity'].values())]
                choices[arm] = min(possible, key=lambda t: (tests[str(t)]['point']['breakdown'].get('explicit_nonship', 0),
                                   tests[str(t)]['point']['fp'], t), default=None)
            summary['late_read_before_lock'] = False
        else:
            choices = base.read(lock)['selection']
            summary.update(lock_sha256=base.digest(lock), matched_rejection_count={
                str(t): {arm: score(arm, t, equal=True) for arm in ARMS} for t in DIAGNOSTICS})
            covered_nonships = sum(p['supported'].get('explicit_nonship', 0) for p in summary['support'].values())
            covered_extras = covered_nonships + sum(p['supported'].get('unmatched', 0) for p in summary['support'].values())
            summary['delete_only_coverage_bounds'] = dict(known_nonship=covered_nonships,
                fixed_false_floor_known_only=frozen['point']['fp'] - covered_nonships,
                fixed_false_floor_all_covered_no_ship_edge=frozen['point']['fp'] - covered_extras)
        final = {arm: score(arm, t) for arm, t in choices.items()}
        summary.update(selection=choices, frozen_outcomes=final)
        rank.engine.save(output / FILES[not early], summary)
        print(phase, choices, {arm: (v['point']['tp'], v['point']['fp']) for arm, v in final.items()}, flush=True)

    with TemporaryDirectory(prefix='west_crosspol_holdout_parent_', dir=output) as tmp:
        stage = Path(tmp)
        stack.run(project, data, stage, observer=observe)
        for name in FILES:
            assert (stage / name).read_bytes() == (base.STACK / name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    assert all((HERE / name).exists() == args.verify for name in FILES)
    with TemporaryDirectory(prefix='west_crosspol_holdout_', dir=args.data) as tmp:
        out = Path(tmp)
        run(args.project, args.data, out)
        for name in FILES:
            if args.verify:
                assert (out / name).read_bytes() == (HERE / name).read_bytes(), name
            else:
                (out / name).replace(HERE / name)
    if args.verify:
        verification = dict(byte_exact={name: sha256((HERE / name).read_bytes()).hexdigest() for name in FILES},
                            formal_confirmation_scored=False)
        (HERE / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
