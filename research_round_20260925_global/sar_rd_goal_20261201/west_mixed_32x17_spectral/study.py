"""Read and score fixed-center 32×17 candidate windows in one public archive pass."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import runpy
import time

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ARMS = ('brightness', 'zero', 'average')
ANCHORS = ('graph', 'calls', 'marks', 'role', 'facility', 'product')


def valid_samples(raw, geo, t, x, pulses, columns):
    tt = t[:, None] + np.arange(-pulses // 2, pulses // 2)
    xx = x[:, None] + np.arange(-(columns // 2), columns // 2 + 1)
    bounds = (tt[:, 0] >= 0) & (tt[:, -1] < len(raw)) & (xx[:, 0] >= 0) & (xx[:, -1] < raw.shape[1])
    i = np.flatnonzero(bounds)
    accepted = geo.valid(tt[i, :, None], xx[i, None, :]).all(axis=(1, 2))
    i = i[accepted]
    wave = raw[tt[i, :, None], xx[i, None, :]]
    usable = (np.isfinite(wave).all(axis=(1, 2)) & (wave != 0).any(axis=1).all(axis=1)
              & (wave != 0).any(axis=2).all(axis=1))
    return i[usable], wave[usable]


def initialize(frame):
    if 'strict64' not in frame:
        n = len(frame['calls'])
        frame['strict64'] = np.zeros(n, dtype=bool)
        frame['margin32'] = np.full(n, -np.inf)
        frame['source32'] = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        frame['central32'] = np.full((n, 32, 17), np.nan + 1j*np.nan, dtype=np.complex64)


def process_chip(project, native, api, frame, raw, chart, swath):
    initialize(frame)
    inverse, _, sensor = api[6:9]
    header = native['source_header'](project, chart, frame['product'], str(swath))
    safe = project / 'engineering_local' / 'safe_annotations'
    native['ordinary'](safe / frame['product'] / f'IW{swath}.xml')
    geo = sensor(header, safe, len(raw))[0]
    corners = np.column_stack(frame['forward'](geo.longitudes, geo.latitudes))
    center = corners.mean(axis=0)
    ids = np.asarray(frame['tree'].query_ball_point(center, np.linalg.norm(corners - center, axis=1).max() + 100.), int)
    if not len(ids):
        return False
    row, col = inverse(geo, frame['lat'][ids], frame['lon'][ids])
    inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
    ids, row, col = ids[inside], row[inside], col[inside]
    if not len(ids):
        return False
    t, x = np.floor(np.column_stack((geo.pulse(row), col)) + .5).astype(int).T
    candidates = np.flatnonzero(~frame['strict64'][ids])
    supported, _ = valid_samples(raw, geo, t[candidates], x[candidates], 64, 33)
    frame['strict64'][ids[candidates[supported]]] = True
    margin = np.minimum.reduce((row, 511 - row, col, 511 - col, t - 16, len(raw) - t - 16,
                                x - 8, raw.shape[1] - x - 9))
    highest = frame['margin32'][ids]
    prev_chart = frame['source32'][ids]
    take = (margin > highest) | ((margin == highest) & (chart < prev_chart))
    eligible = np.flatnonzero((margin >= 0) & take)
    measured, samples = valid_samples(raw, geo, t[eligible], x[eligible], 32, 17)
    if not len(measured):
        return False
    chosen = eligible[measured]
    idx = ids[chosen]
    frame['central32'][idx] = samples
    frame['margin32'][idx] = margin[chosen]
    frame['source32'][idx] = chart
    return True


def scopes(frame):
    short, strict = np.isfinite(frame['margin32']), frame['strict64']
    return {'all_32': short, '32_without_64x33': short & ~strict, 'common_32_and_64x33': short & strict,
            '64x33_without_32': strict & ~short, 'all_64x33': strict, 'neither': ~short & ~strict}


def summarize_support(scene, prior):
    results = {}
    for day in DAYS:
        frame = scene[day]
        role, facility = frame['role'], frame['facility']
        domain = scopes(frame)
        base = prior['count'](role, np.ones(len(role), dtype=bool))
        strata = {'all': np.ones(len(role), dtype=bool), 'outside_facility_50m': ~facility,
                  'inside_facility_50m': facility}
        output = {k: {name: prior['count'](role, which & mask) for name, mask in domain.items()}
                  for k, which in strata.items()}
        results[day] = dict(population=base, by_scope=output)
    return results


def evaluate(scene, history, models, feature_sets, prior, relative):
    branches = {}
    for name in ('all_32', '32_without_64x33', 'common_32_and_64x33'):
        routed = {'scoring': scene['scoring']}
        for day in DAYS:
            frame = scene[day]
            active = scopes(frame)[name]
            waves = frame['central32'][active]
            values = [feature_sets(wave) for wave in waves]
            if not len(values):
                raise ValueError(f'No measured windows for {name} in {day}')
            matrices = {}
            for arm in ARMS:
                features = np.vstack([v[arm] for v in values])
                matrices[arm] = np.full((len(active), features.shape[1]), np.nan)
                matrices[arm][active] = features
            # The inherited scoring function's integer flag indicates observed rows.
            # It does not provide waveform input or set the real aperture length.
            routed[day] = dict(**{key: frame[key] for key in ANCHORS}, width=np.where(active, 128, 0),
                               spectral_features=matrices)
        output = prior['readout'](routed, history, {'evaluated_products': {scene[d]['product'] for d in DAYS},
                                                   'models': models}, relative)
        branches[name] = dict(actual_pulses=32, actual_slant_columns=17, minimum_retained_ships=132,
                             total_support_billed_lower_bound=output['unsupported_billed_lower_bound'],
                             results=output['results']['short_32'])
    return branches


def main(project, data):
    project, data = project.resolve(), data.resolve()
    prior = runpy.run_path(str(PUBLIC / 'west_mixed_spectral_frozen/study.py'))
    relative = runpy.run_path(str(PUBLIC / 'west_mixed_relative_doppler/study.py'))
    history, scene, native, api = relative['prepare'](project, data)
    with patch.dict(relative['stream'].__globals__, {'process_chip': process_chip}):
        receipt = relative['stream'](project, data, scene, native, api)
    supported = summarize_support(scene, prior)
    checked = prior['read'](PUBLIC / 'west_mixed_spectral_support_causes/results.json')['by_day']
    for day in DAYS:
        for group, scope in supported[day]['by_scope'].items():
            expected = checked[day][group]['windows']
            for key, window in (('all_32', '32x17'), ('all_64x33', '64x33')):
                if scope[key] != expected[window]['stage_pass']['accepted']:
                    raise ValueError(f'Candidate roles diverge from the independently run raw support audit: {day} {key}')
        print(day, 'valid 32×17', sum(supported[day]['by_scope']['all']['all_32'].values()),
              'without 64×33', sum(supported[day]['by_scope']['all']['32_without_64x33'].values()), flush=True)
    prior['save'](HERE / 'waveform_support.json', dict(by_day=supported, public_waveform_read=receipt,
                                                     formal_confirmation_scored=False))
    source = HERE / 'model.py'
    for _ in range(18):
        if source.is_file():
            break
        print('Measured 32×17 waves ready. Waiting for the ordinary eight-scene fit.', flush=True)
        time.sleep(10)
    model = runpy.run_path(str(source))
    models, training = model['predictions'](project, data)
    prior['save'](HERE / 'training.json', training)
    branches = evaluate(scene, history, models, model['feature_sets'], prior, relative)
    prior['save'](HERE / 'results.json', dict(baseline=history['baseline'], by_day=supported, policies=branches,
        public_waveform_read=receipt, historical_only=True, formal_confirmation_scored=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    main(args.project, args.data)
