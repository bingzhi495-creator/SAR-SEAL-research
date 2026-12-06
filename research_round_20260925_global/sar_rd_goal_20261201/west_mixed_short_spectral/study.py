"""Compare fixed-center 64- and 128-pulse classifiers on exact crop support."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import json
import runpy
import time

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ARMS = ('brightness', 'zero', 'average')
REGIMES = {'same_chip_64': ('short_64', 'paired64'),
           'same_chip_128': ('matched_128', 'paired128'),
           'all_64': ('short_64', 'full64'), 'all_128': ('matched_128', 'full128'),
           '64_only_no_128': ('short_64', 'only64')}
COLUMNS = np.arange(-16, 17)


def raw_supported(wave):
    return (np.isfinite(wave).all(axis=(1, 2)) & (wave != 0).any(axis=1).all(axis=1)
            & (wave != 0).any(axis=2).all(axis=1))


def sample(raw, geo, pulse, distance, length):
    t, x = pulse[:, None] + np.arange(-length // 2, length // 2), distance[:, None] + COLUMNS
    okay = (t[:, 0] >= 0) & (t[:, -1] < len(raw)) & (x[:, 0] >= 0) & (x[:, -1] < raw.shape[1])
    bounded = np.flatnonzero(okay)
    observed = geo.valid(t[bounded, :, None], x[bounded, None, :]).all(axis=(1, 2))
    ids = bounded[observed]
    wave = raw[t[ids, :, None], x[ids, None, :]]
    good = raw_supported(wave)
    return ids[good], wave[good]


def initialize(frame):
    if 'window' in frame:
        return
    size = len(frame['calls'])
    frame['quality'] = {n: np.full(size, -np.inf) for n in (64, 128)}
    frame['source'] = {n: np.full(size, np.iinfo(np.int64).max, dtype=np.int64) for n in (64, 128)}
    frame['window'] = {name: np.full((size, count, 33), np.nan + 1j*np.nan, dtype=np.complex64)
                       for name, count in (('full64', 64), ('full128', 128), ('same_chip64', 64))}


def process_chip(project, native, api, frame, raw, chart, swath):
    initialize(frame)
    inverse, _, sensor = api[6:9]
    header = native['source_header'](project, chart, frame['product'], str(swath))
    safe = project / 'engineering_local' / 'safe_annotations'
    native['ordinary'](safe / frame['product'] / f'IW{swath}.xml')
    geo = sensor(header, safe, len(raw))[0]
    corners = np.column_stack(frame['forward'](geo.longitudes, geo.latitudes))
    mid = corners.mean(axis=0)
    ids = np.asarray(frame['tree'].query_ball_point(mid, np.linalg.norm(corners - mid, axis=1).max() + 100.), int)
    if not len(ids):
        return False
    row, col = inverse(geo, frame['lat'][ids], frame['lon'][ids])
    boundary = np.minimum.reduce((row, 511 - row, col, 511 - col))
    t, x = np.floor(np.column_stack((geo.pulse(row), col)) + .5).astype(int).T
    used = False
    for length in (128, 64):
        half = length // 2
        margin = np.minimum.reduce((boundary, t - half, len(raw) - t - half, x - 16, raw.shape[1] - x - 17))
        last = frame['quality'][length][ids]
        source = frame['source'][length][ids]
        prefer = (margin > last) | ((margin == last) & (chart < source))
        candidates = np.flatnonzero((margin >= 0) & prefer)
        admitted, wave = sample(raw, geo, t[candidates], x[candidates], length)
        if not len(admitted):
            continue
        selected = candidates[admitted]
        index = ids[selected]
        frame['window'][f'full{length}'][index] = wave
        frame['quality'][length][index] = margin[selected]
        frame['source'][length][index] = chart
        if length == 128:
            middle = wave[:, 32:96]
            frame['window']['same_chip64'][index] = np.where(raw_supported(middle)[:, None, None], middle, np.nan)
        used = True
    return used


def paired_support(frame):
    windows = frame['window']
    long = np.isfinite(frame['quality'][128])
    short = np.isfinite(frame['quality'][64])
    same = np.isfinite(windows['same_chip64']).all(axis=(1, 2))
    if not (np.all(~same | (long & short)) and np.array_equal(windows['same_chip64'][same], windows['full128'][same, 32:96])):
        raise ValueError('Paired comparison does not use identical support and exact centre of the long crop')
    return {'full64': short, 'full128': long, 'paired64': same, 'paired128': same,
            'only64': short & ~long, 'only128': long & ~short,
            'both_different_chip_only': short & long & ~same,
            'neither': ~short & ~long, 'only128_no_same_chip64': long & ~same}


def custom_scene(scene, branch, feature_sets):
    output = {'scoring': scene['scoring']}
    for day in DAYS:
        source = scene[day]
        domain = paired_support(source)[branch]
        window = ('same_chip64' if branch == 'paired64' else 'full128' if branch in ('paired128', 'full128')
                  else 'full64')
        observed = source['window'][window][domain]
        if not np.isfinite(observed).all():
            raise ValueError('Measured spectrogram domain includes missing IQ')
        evaluated = [feature_sets(w) for w in observed]
        values = {a: np.full((len(domain), 1 if a == 'brightness' else 9), np.nan) for a in ARMS}
        if evaluated:
            for arm in ARMS:
                values[arm][domain] = np.vstack([item[arm] for item in evaluated])
        output[day] = dict(**{k: source[k] for k in ('graph', 'calls', 'marks', 'role', 'facility', 'product')},
                           support=domain, spectral_features=values)
    return output


def evaluate(scene, history, models, features, relative, prior):
    from collections import Counter

    def protect_admission(scope):
        # The existing evaluator takes 128 as the support flag. The actual aperture
        # is checked before this adapter and recorded explicitly in each receipt.
        scene = {'scoring': scope['scoring']}
        for day in DAYS:
            frame = scope[day].copy()
            frame['width'] = np.where(frame.pop('support'), 128, 0)
            scene[day] = frame
        return scene

    outcomes = {}
    for key, (regime, domain) in REGIMES.items():
        scope = custom_scene(scene, domain, features)
        if not all(scope[d]['support'].any() for d in DAYS):
            if key != '64_only_no_128':
                raise ValueError('Missing one full acquisition in a primary comparison')
            outcomes[key] = dict(status='not_scored_missing_entire_date')
            continue
        outcome = prior['readout'](protect_admission(scope), history,
            {'evaluated_products': {scope[d]['product'] for d in DAYS}, 'models': {regime: models[regime]}}, relative)
        outcomes[key] = dict(actual_pulses=(128 if regime == 'matched_128' else 64),
                             total_support_billed_lower_bound=outcome['unsupported_billed_lower_bound'],
                             results=outcome['results'][regime])
    source = {}
    for day in DAYS:
        frame = scene[day]
        roles = frame['role']
        domain = paired_support(frame)
        short, long = domain['full64'], domain['full128']
        common = domain['paired64']
        strata = {'all': np.ones(len(roles), dtype=bool), 'facility_50m_outside': ~frame['facility'],
                  'facility_50m_inside': frame['facility']}
        source[day] = dict(population=dict(Counter(roles)),
            support_by_scope={name: {k: prior['count'](roles, select & support) for k, support in domain.items()}
                              for name, select in strata.items()},
            independent_short_from_different_crop=int((common & (frame['source'][64] != frame['source'][128])).sum()),
            raw_short_supported=int(short.sum()), raw_long_supported=int(long.sum()))
    return dict(baseline=history['baseline'], support=source, policy=outcomes,
                exact_same_source_long_short=True, formal_confirmation_scored=False)


def main(project, data):
    project, data = project.resolve(), data.resolve()
    prior = runpy.run_path(str(PUBLIC / 'west_mixed_spectral_frozen/study.py'))
    relative = runpy.run_path(str(PUBLIC / 'west_mixed_relative_doppler/study.py'))
    history, scene, native, api = relative['prepare'](project, data)
    with patch.dict(relative['stream'].__globals__, {'process_chip': process_chip}):
        receipt = relative['stream'](project, data, scene, native, api)
    prior_support = prior['read'](PUBLIC / 'west_mixed_spectral_frozen/waveform_support.json')['by_day']
    scores = {}
    for day in DAYS:
        frame = scene[day]
        support = paired_support(frame)
        scores[day] = {key: prior['count'](frame['role'], mask) for key, mask in support.items()}
        if scores[day]['full128'] != prior_support[day]['available_128x33']:
            raise ValueError('Physical 128 support differs from the independently measured prior cohort')
        print(day, {k: int(v.sum()) for k, v in support.items()}, flush=True)
    prior['save'](HERE / 'waveform_support.json', dict(by_day=scores, public_waveform_read=receipt,
                                                      formal_confirmation_scored=False))
    module_path = HERE / 'model.py'
    for _ in range(18):
        if module_path.is_file():
            break
        print('Waveform support saved. Waiting for the ordinary per-aperture fit.', flush=True)
        time.sleep(10)
    model = runpy.run_path(str(module_path))
    models, training = model['predictions'](project, data)
    prior['save'](HERE / 'training.json', training)
    outcome = evaluate(scene, history, models, model['feature_sets'], relative, prior)
    prior['save'](HERE / 'results.json', {**outcome, 'public_waveform_read': receipt})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    main(args.project, args.data)
