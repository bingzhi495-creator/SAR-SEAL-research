"""Replay three published spectral readouts at the ordinary exact West point."""

from argparse import ArgumentParser
from collections import Counter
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
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
QUOTAS = (.05, .1, .2)
MOMENTS = np.arange(-64, 64)
COLUMNS = np.arange(-16, 17)


def save(path, result):
    path.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def read(path):
    return json.loads(path.read_bytes())


def sample(raw, geo, pulse, distance):
    """Exactly match the source models' nearest centered rectangular input."""
    t, x = pulse[:, None] + MOMENTS, distance[:, None] + COLUMNS
    okay = ((t[:, 0] >= 0) & (t[:, -1] < len(raw)) & (x[:, 0] >= 0) & (x[:, -1] < raw.shape[1]))
    bounded = np.flatnonzero(okay)
    observed = geo.valid(t[bounded, :, None], x[bounded, None, :]).all(axis=(1, 2))
    indices = bounded[observed]
    wave = raw[t[indices, :, None], x[indices, None, :]]
    accepted = np.isfinite(wave).all(axis=(1, 2))
    accepted &= (wave != 0).any(axis=1).all(axis=1) & (wave != 0).any(axis=2).all(axis=1)
    return indices[accepted], wave[accepted]


def processor(features):
    def process_chip(project, native, api, frame, raw, chart, swath):
        inverse, _, sensor = api[6:9]
        header = native['source_header'](project, chart, frame['product'], str(swath))
        safe = project / 'engineering_local/safe_annotations'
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
        margin = np.minimum.reduce((boundary, t - 64, len(raw) - t - 64, x - 16, raw.shape[1] - x - 17))
        prefer = (margin > frame['margin'][ids]) | ((margin == frame['margin'][ids]) & (chart < frame['chart'][ids]))
        candidates = np.flatnonzero((margin >= 0) & prefer)
        idx, waves = sample(raw, geo, t[candidates], x[candidates])
        if not len(idx):
            return False
        chosen = candidates[idx]
        if 'spectral_features' not in frame:
            size = len(frame['calls'])
            frame['spectral_features'] = {a: np.full((size, 1 if a == 'brightness' else 9), np.nan) for a in ARMS}
        for pos, waveform in zip(ids[chosen], waves, strict=True):
            value = features(waveform, 0.)
            for arm in ARMS:
                frame['spectral_features'][arm][pos] = value[arm]
        frame['margin'][ids[chosen]] = margin[chosen]
        frame['chart'][ids[chosen]] = chart
        frame['width'][ids[chosen]] = 128
        return True

    return process_chip


def count(role, select):
    return {name: int((role[select] == name).sum()) for name in ROLES}


def readout(scene, history, model, relative):
    rank, cut, n, area = scene['scoring']
    snapshot = rank.engine.earlier_score.snapshot
    compare = runpy.run_path(str(PUBLIC / 'west_residual_coherence/study.py'))['compare']
    by_day = {}
    for day in DAYS:
        frame = scene[day]
        role = frame['role']
        ready = frame['width'] == 128
        if not ready.any():
            raise ValueError('No actual 128×33 candidate windows in an entire acquisition')
        if frame['product'] not in model['evaluated_products']:
            raise ValueError('The scene is outside the declared model-overlap audit')
        if any(not np.array_equal(np.isfinite(frame['spectral_features'][k]).all(axis=1), ready) for k in ARMS):
            raise ValueError('The three readouts must have exactly common measured support')
        lacking = count(role, ~ready)
        by_day[day] = dict(population=count(role, np.ones(len(role), dtype=bool)),
            support_128x33_by_role=count(role, ready), unsupported=lacking,
            unsupported_billed_lower_bound=lacking['explicit_nonship'] + lacking['unmatched'],
            scopes={group: dict(population=count(role, mask), support_128x33=count(role, mask & ready))
                    for group, mask in (('facility_outside_50m', ~frame['facility']),
                                        ('facility_inside_50m', frame['facility']))})
    fixed = {}
    for regime, arms in model['models'].items():
        outcome = {}
        for arm, (predictor, cut_model) in arms.items():
            scored = {name: {} for name in ('fixed', *(str(q) for q in QUOTAS))}
            diagnostic = {}
            for day in DAYS:
                frame = scene[day]
                role = frame['role']
                support = frame['width'] == 128
                score = np.full(len(role), np.nan)
                score[support] = predictor(frame['spectral_features'][arm][support])
                if not np.isfinite(score[support]).all():
                    raise ValueError('Expected one finite model score per measured candidate')
                candidates = np.flatnonzero(support)
                ordered = candidates[np.argsort(score[candidates], kind='stable')]
                rules = {'fixed': support & (score < cut_model)}
                for q in QUOTAS:
                    selected = np.zeros(len(role), dtype=bool)
                    selected[ordered[:int(q * len(ordered))]] = True
                    rules[str(q)] = selected
                for rule, keep in rules.items():
                    scored[rule][day] = frame['graph'].mark(frame['calls'][~keep])

                def auc(scope):
                    known = scope & support & np.isin(role, ('tp', 'explicit_nonship'))
                    label = role[known] == 'tp'
                    return dict(support_by_role=count(role, scope & support),
                                score_auc=relative['pair_auc'](score[known], label),
                                original_score_auc=relative['pair_auc'](frame['calls'][known, 0], label))

                diagnostic[day] = dict(removed_by_original_role={r: count(role, m) for r, m in rules.items()},
                    known_auc={'all': auc(np.ones(len(role), dtype=bool)),
                               'outside_facility_50m': auc(~frame['facility']), 'inside_facility_50m': auc(frame['facility'])})
            outcome[arm] = dict(by_day=diagnostic, threshold=float(cut_model), branches={rule: dict(
                point=snapshot(rank.engine.rank_inputs(marks), cut, n, area),
                ship_identities={day: compare(scene[day]['marks'], marks[day]) for day in DAYS})
                for rule, marks in scored.items()})
        fixed[regime] = outcome
    return dict(source_baseline=history['baseline'], by_day=by_day, results=fixed, formal_confirmation_scored=False,
                retrospectively_scored_development_only=True, target_recall_ship_count=(4*n+4)//5,
                unsupported_billed_lower_bound=sum(x['unsupported_billed_lower_bound'] for x in by_day.values()),
                no_short_aperture_substitution=True)


def main(project, data):
    project, data = project.resolve(), data.resolve()
    relative = runpy.run_path(str(PUBLIC / 'west_mixed_relative_doppler/study.py'))
    history, scene, native, api = relative['prepare'](project, data)
    source = runpy.run_path(str(PUBLIC / 'rd_disjoint_spectral_rank/study.py'))
    with patch.dict(relative['stream'].__globals__, {'process_chip': processor(source['feature_sets'])}):
        observed = relative['stream'](project, data, scene, native, api)
    evaluated = {d: scene[d]['product'] for d in DAYS}
    for day, product in evaluated.items():
        ready = scene[day]['width'] == 128
        print(day, 'valid original 128×33 waves', int(ready.sum()), '/', len(ready), flush=True)
    save(HERE / 'waveform_support.json', dict(by_day={d: dict(population=len(scene[d]['calls']),
                    available_128x33=count(scene[d]['role'], scene[d]['width'] == 128)) for d in DAYS},
                    read_receipt=observed, formal_confirmation_scored=False))
    # Keep wave features in memory if the independently constructed model is still being prepared.
    model_module = HERE / 'model.py'
    for _ in range(12):
        if model_module.is_file():
            break
        print('Measured waveform support saved. Waiting for the ordinary eight-scene model branch.', flush=True)
        time.sleep(10)
    model = runpy.run_path(str(model_module))
    models, receipt = model['predictions'](project, data)
    save(HERE / 'training.json', receipt)
    outcome = readout(scene, history, {'evaluated_products': set(evaluated.values()), 'models': models}, relative)
    save(HERE / 'results.json', {**outcome, 'public_waveform_read': observed})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    main(args.project, args.data)
