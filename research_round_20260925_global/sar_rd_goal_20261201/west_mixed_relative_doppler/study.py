"""Compare held half-window relative Doppler in an ordinary public VH archive."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path
import json
import runpy
import sys
import tarfile

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ARMS = ('center', 'near', 'far')
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
WIDTHS = (64, 32)
COLS = np.arange(-8, 9)
CENTER = np.array([7, 8, 9])
NEAR = np.r_[3:6, 11:14]
FAR = np.r_[0:3, 14:17]
COHERENCE = .30
NATURAL_BINS = 1.
QUOTAS = (.05, .1, .2)


def load(path):
    return json.loads(path.read_bytes())


def save(path, result):
    path.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def measure(wave):
    """Return each independent half's frequency in units of its natural FFT bin."""
    if wave.ndim != 3 or wave.shape[1] not in WIDTHS or wave.shape[2] != len(COLS):
        raise ValueError('Expected an array of genuine 64/32-pulse, 17-track VH samples')
    half = wave.shape[1] // 2
    x = wave.astype(np.complex128).reshape(len(wave), 2, half, len(COLS))
    a, b = x[:, :, :-1], x[:, :, 1:]
    denominator = np.sqrt(np.sum(abs(a) ** 2, axis=2) * np.sum(abs(b) ** 2, axis=2))
    lag = np.divide(np.sum(a.conj() * b, axis=2), denominator,
                    out=np.zeros_like(denominator, dtype=np.complex128), where=denominator > 0)
    moments = np.stack([lag[:, :, ix].mean(axis=2) for ix in (CENTER, NEAR, FAR)], axis=1)
    c, near, far = np.moveaxis(moments, 1, 0)
    phase = np.stack((c, c * near.conj(), c * far.conj()), axis=1)
    return np.angle(phase) * half / (2 * np.pi), np.abs(moments).min(axis=(1, 2))


def parent_samples(geo, t, bins):
    """Apply the per-pulse SAFE parent-valid samples to both interpolation inputs."""
    row, col = geo.focused(t, bins)
    row = np.rint(row).astype(int) + geo.burst_row - 1
    col = np.rint(col).astype(int) + geo.first_sample - 1
    first, last = geo.first_valid, geo.last_valid
    safe = np.clip(row, 0, len(first) - 1)
    return (row >= 0) & (row < len(first)) & (first[safe] >= 0) & (col >= first[safe]) & (col <= last[safe])


def crop(raw, prm, coordinate, width, phase_coordinates):
    center, row, col = coordinate.T
    times = center.astype(int)[:, None] + np.arange(-width // 2, width // 2)
    time_ok = (times[:, 0] >= 0) & (times[:, -1] < len(raw))
    candidates = np.flatnonzero(time_ok)
    times, row, col = times[time_ok], row[time_ok], col[time_ok, None] + COLS
    distance, _, _ = phase_coordinates(prm, times[:, :, None], row[:, None, None], col[:, None])
    bounded = np.all((distance >= 0) & (distance < 511), axis=(1, 2))
    left = np.floor(distance[bounded]).astype(int)
    times, row, col = times[bounded], row[bounded], col[bounded]
    t = times[:, :, None]
    valid = (parent_samples(prm[0], t, left) & parent_samples(prm[0], t, left + 1)).all(axis=(1, 2))
    if not valid.any():
        return np.empty(0, dtype=int), None
    source = candidates[bounded][valid]
    distance, left, t = distance[bounded][valid], left[valid], t[valid]
    alpha = distance - left
    first, second = raw[t, left], raw[t, left + 1]
    wave = (1 - alpha) * first + alpha * second
    middle = center[source] - .5
    _, frequency, slope = phase_coordinates(prm, middle[:, None], row[valid, None], col[valid])
    time = t - middle[:, None, None]
    wave *= np.exp(-2j * np.pi * (time * frequency[:, None, :] + .5 * time ** 2 * slope[:, None, :]))
    valid = np.isfinite(wave).all(axis=(1, 2))
    halves = wave.reshape(len(wave), 2, width // 2, len(COLS))
    for ix in (CENTER, NEAR, FAR):
        valid &= (np.abs(halves[:, :, :, ix]) > 0.).any(axis=2).all(axis=(1, 2))
    return source[valid], wave[valid]


def prepare(project, data):
    original_paths, original_modules = sys.path.copy(), set(sys.modules)
    exact = runpy.run_path(str(PUBLIC / 'west_mixed_exact_cross_track_replay/study.py'))['replay']
    phases, scenes, _ = exact(project, data, data / 'west_opposite_track_measure_tmp')
    scene, history = scenes['historical'], phases['historical']
    catalogue = runpy.run_path(str(PUBLIC / 'west_facility_conditional/catalog.py'))
    facility = runpy.run_path(str(PUBLIC / 'west_residual_reference_subtypes/facility.py'))
    catalogue['catalogue'].__globals__['get'] = facility['read_json']
    baseline = load(PUBLIC / 'west_mixed_bathymetry_recheck/results.json')['by_day']
    for day in DAYS:
        frame = scene[day]
        mask, _ = facility['measure_sites'](catalogue, scene['scoring'][0], project, data, day, frame['calls'])
        frame['facility'] = mask['site50']
        if Counter(frame['role'][~frame['facility']]) != Counter(baseline[day]['outside_facility_by_role']):
            raise ValueError('Facility strata do not reproduce ordinary exact-point replay')

    sys.path[:] = original_paths
    for name in set(sys.modules) - original_modules:
        file = getattr(sys.modules[name], '__file__', None)
        if file and (PUBLIC in Path(file).parents or project in Path(file).parents):
            del sys.modules[name]
    sys.path.insert(0, str(PUBLIC / 'west_native_window_transfer'))
    native = runpy.run_path(str(PUBLIC / 'west_native_window_transfer/extract.py'))
    api = native['bind'](project)
    return history, scene, native, api


def source_indices(project, data, scene, native):
    chart_to_day = {}
    for day in DAYS:
        frame = scene[day]
        rosters = data / 'native_rd_chart_rerank/derived' / f'{day}_chart.npz'
        with native['load'](rosters) as bank:
            charts = dict(zip(bank['ids'].astype(int), bank['swath'].astype(int), strict=True))
        expected = load(native['ordinary'](project / 'later_acquisitions' / day / 'reference.json'))
        if len(charts) != expected['n_chips']:
            raise ValueError('Exact published chart roster changed')
        frame['product'] = expected['product']
        frame['tree'] = cKDTree(frame['centers'])
        xy = frame['centers']
        geographic = Transformer.from_crs(32600 + frame['zone'], 4326, always_xy=True).transform
        frame['lon'], frame['lat'] = geographic(*xy.T)
        forward = Transformer.from_crs(4326, 32600 + frame['zone'], always_xy=True).transform
        frame['forward'] = forward
        size = len(frame['calls'])
        frame['width'] = np.zeros(size, dtype=int)
        frame['margin'] = np.full(size, -np.inf)
        frame['chart'] = np.full(size, np.iinfo(np.int64).max, dtype=np.int64)
        frame['f'] = np.full((size, 3, 2), np.nan)
        frame['coherence'] = np.full(size, np.nan)
        for chart, swath in charts.items():
            if chart in chart_to_day:
                raise ValueError('Duplicate chart in the common source roster')
            chart_to_day[chart] = (day, swath)
    return chart_to_day


def process_chip(project, native, api, frame, raw, chart, swath):
    inverse, phase, sensor = api[6:9]
    header = native['source_header'](project, chart, frame['product'], str(swath))
    safe = project / 'engineering_local' / 'safe_annotations'
    native['ordinary'](safe / frame['product'] / f'IW{swath}.xml')
    prm = sensor(header, safe, len(raw))
    geo = prm[0]
    corners = np.column_stack(frame['forward'](geo.longitudes, geo.latitudes))
    mid = corners.mean(axis=0)
    ids = np.asarray(frame['tree'].query_ball_point(mid, np.linalg.norm(corners - mid, axis=1).max() + 100.), int)
    if not len(ids):
        return False
    row, col = inverse(geo, frame['lat'][ids], frame['lon'][ids])
    margin = np.minimum.reduce((row, 511 - row, col - 8, 503 - col))
    center = np.rint(geo.pulse(row) + .5)
    coordinates = np.column_stack((center, row, col))
    useful = False
    for width in WIDTHS:
        better_tie = (margin > frame['margin'][ids]) | ((margin == frame['margin'][ids]) & (chart < frame['chart'][ids]))
        better = (width > frame['width'][ids]) | ((width == frame['width'][ids]) & better_tie)
        j = np.flatnonzero((margin >= 0) & better)
        if not len(j):
            continue
        keep, samples = crop(raw, prm, coordinates[j], width, phase)
        if not len(keep):
            continue
        use = j[keep]
        records = ids[use]
        frame['f'][records], frame['coherence'][records] = measure(samples)
        frame['width'][records] = width
        frame['margin'][records] = margin[use]
        frame['chart'][records] = chart
        useful = True
    return useful


def stream(project, data, scene, native, api):
    import zstandard

    chart_to_day = source_indices(project, data, scene, native)
    root = native['ordinary'](project / 'intake_local/range_cache/train/range_compressed_rescaled')
    unit, snapshot = api[-3:-1]
    length = int(native['ordinary'](root / 'length.txt').read_text())
    for index in range((length + unit - 1) // unit):
        native['ordinary'](root / f'{index:05d}.bin')
    source = snapshot(root)
    if source.total != source.limit:
        raise ValueError('The ordinary public archive is incomplete')
    seen, useful = set(), Counter()
    with zstandard.ZstdDecompressor().stream_reader(source, closefd=False) as uncompressed, \
            tarfile.open(fileobj=uncompressed, mode='r|', bufsize=2**20) as archive:
        for member in archive:
            match = native['MEMBER'].fullmatch(Path(member.name).name)
            if not match or match[2] != 'vh':
                continue
            chart = int(match[5])
            if chart not in chart_to_day:
                continue
            day, swath = chart_to_day[chart]
            if day != match[3] or str(swath) != match[4] or chart in seen or not member.isfile():
                raise ValueError('Measured member disagrees with the public roster')
            if not 0 < member.size < 16_000_000:
                raise ValueError('Unexpected member size in public archive')
            raw = np.load(BytesIO(archive.extractfile(member).read()), allow_pickle=False)
            if raw.dtype != np.complex64 or raw.ndim != 2 or raw.shape[1] != 512:
                raise ValueError('Expected original range-compressed VH complex64')
            useful[day] += process_chip(project, native, api, scene[day], raw, chart, swath)
            seen.add(chart)
            if len(seen) % 50 == 0:
                print(f'{len(seen)} / {len(chart_to_day)} public VH chips scanned, archive offset {source.offset:,}', flush=True)
            if len(seen) == len(chart_to_day):
                break
    if set(chart_to_day) != seen:
        raise ValueError('Not all required public VH members were observed')
    return dict(archive_stream_bytes=source.offset, original_archive_size=source.total,
                selected_public_vh_members=len(seen), useful_members_by_day=dict(useful), staged_waveforms=False)


def count(role, select):
    return {name: int((role[select] == name).sum()) for name in ROLES}


def pair_auc(score, ship):
    n = int(ship.sum())
    return float((rankdata(score)[ship].sum() - n * (n + 1) / 2) / (n * (len(ship) - n))) \
        if n and n < len(ship) else None


def analyze(scene, history):
    rank, cut, n, area = scene['scoring']
    compare = runpy.run_path(str(PUBLIC / 'west_residual_coherence/study.py'))['compare']
    reviewed = {}
    evaluations = {a: {kind: {} for kind in ('fixed', *(str(q) for q in QUOTAS))} for a in ARMS}
    for day in DAYS:
        frame = scene[day]
        role, width, f, site = (frame[name] for name in ('role', 'width', 'f', 'facility'))
        common = (width > 0) & (frame['coherence'] >= COHERENCE)
        near_zero = np.max(abs(f), axis=-1)
        persistent = ((np.sign(f[:, :, 0]) == np.sign(f[:, :, 1]))
                      & (np.min(abs(f), axis=-1) >= NATURAL_BINS)
                      & (abs(f[:, :, 0] - f[:, :, 1]) <= NATURAL_BINS))
        reviewed[day] = dict(widths_by_role={str(w): count(role, width == w) for w in (0, *WIDTHS)},
                             scopes={}, by_arm={})
        for region, scope in (('all', np.ones(len(role), dtype=bool)), ('facility_outside_50m', ~site),
                              ('facility_inside_50m', site)):
            known = scope & common & np.isin(role, ('tp', 'explicit_nonship'))
            tp = role[known] == 'tp'
            reviewed[day]['scopes'][region] = dict(population=count(role, scope),
                coherent_support=count(role, scope & common), original_score_auc=pair_auc(frame['calls'][known, 0], tp),
                arms={arm: dict(near_zero_both=count(role, scope & common & (near_zero[:, j] <= NATURAL_BINS)),
                                shift_persistent=count(role, scope & common & persistent[:, j]),
                                auc_min_max_distance_from_zero=pair_auc(near_zero[known, j], tp))
                      for j, arm in enumerate(ARMS)})
        for j, name in enumerate(ARMS):
            rows = np.flatnonzero(common)
            order = rows[np.argsort(near_zero[rows, j], kind='stable')]
            removed = {'fixed': common & (near_zero[:, j] <= NATURAL_BINS)}
            for q in QUOTAS:
                selected = np.zeros(len(common), dtype=bool)
                selected[order[:int(q * len(order))]] = True
                removed[str(q)] = selected
            for rule, reject in removed.items():
                evaluations[name][rule][day] = frame['graph'].mark(frame['calls'][~reject])
            reviewed[day]['by_arm'][name] = {rule: count(role, drop) for rule, drop in removed.items()}
        unsupported = count(role, ~common)
        reviewed[day]['unsupported_billed_lower_bound'] = unsupported['explicit_nonship'] + unsupported['unmatched']
        print(day, 'waveform/relative Doppler support', int((width > 0).sum()), int(common.sum()), flush=True)
    report = {}
    snapshot = rank.engine.earlier_score.snapshot
    for name, arm in evaluations.items():
        report[name] = {rule: dict(point=snapshot(rank.engine.rank_inputs(marks), cut, n, area),
                                  ship_identities={d: compare(scene[d]['marks'], marks[d]) for d in DAYS})
                        for rule, marks in arm.items()}
    return dict(baseline=history['baseline'], by_day=reviewed, comparisons=report, prefix_loss_rule='historical_only',
                fixed_coherence=COHERENCE, fixed_half_natural_bins=NATURAL_BINS, primary_arm='near',
                newly_fitted_parameters=0, formal_confirmation_scored=False)


def main(project, data):
    history, scene, native, api = prepare(project.resolve(), data.resolve())
    receipt = stream(project.resolve(), data.resolve(), scene, native, api)
    save(HERE / 'results.json', {**analyze(scene, history), 'public_waveform_read': receipt})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    main(args.project, args.data)
