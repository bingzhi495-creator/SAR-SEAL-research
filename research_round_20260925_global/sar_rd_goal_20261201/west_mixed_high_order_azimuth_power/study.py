"""Read fixed matched VH powers on the complete ordinary West candidate queue."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
ARMS = {'first': (0,), 'second': (1,), 'third': (2,),
        'high': (1, 2), 'first_and_high': (0, 1, 2)}
AXES = ('true', 'rotation')
MIB = 1 << 20
PRIMARY_LIMIT = 350 * MIB
MAX_LIMIT = 550 * MIB
PEAK_DB = 10.
DIFFERENCE_DB = 3.
MIN_SAMPLES = 16


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def prepare(project, data):
    initial_path, initial_modules = sys.path.copy(), set(sys.modules)
    old = PUBLIC / 'west_mixed_exact_cross_track_replay'
    exact = runpy.run_path(str(old / 'study.py'))['replay']
    phases, scenes, _ = exact(project, data, data / 'west_opposite_track_measure_tmp')
    scene = scenes['historical']
    rank = scene['scoring'][0]
    prox = runpy.run_path(str(PUBLIC / 'west_residual_reference_subtypes/facility.py'))
    catalogue = runpy.run_path(str(PUBLIC / 'west_facility_conditional/catalog.py'))
    catalogue['catalogue'].__globals__['get'] = prox['read_json']
    baseline = load(PUBLIC / 'west_mixed_bathymetry_recheck/results.json')['by_day']
    for day in DAYS:
        frame = scene[day]
        flags, _ = prox['measure_sites'](catalogue, rank, project, data, day, frame['calls'])
        frame['facility'] = flags['site50']
        if Counter(frame['role'][~frame['facility']]) != Counter(baseline[day]['outside_facility_by_role']):
            raise ValueError('Facility-outside role counts changed in the exact replay')
    # Restore each historical script's standalone module resolution before native geometry.
    sys.path[:] = initial_path
    for name in set(sys.modules) - initial_modules:
        file = getattr(sys.modules[name], '__file__', None)
        if file and (PUBLIC in Path(file).parents or project in Path(file).parents):
            del sys.modules[name]
    geometry = runpy.run_path(str(PUBLIC / 'west_mixed_high_order_azimuth_support/study.py'))
    burst = runpy.run_path(str(PUBLIC / 'west_burst_dual_look/burst_coverage.py'))
    assignment = runpy.run_path(str(PUBLIC / 'west_azimuth_ambiguity/geometry.py'))['Assignment']
    api = burst['native'].bind(project)
    for day in DAYS:
        frame = scene[day]
        calls = frame['calls']
        offset, valid = geometry['exact_geometry'](data, project, day, calls, api, burst, assignment)
        if not valid.all():
            raise ValueError('The previously complete native candidate geometry has changed')
        windows = geometry['windows'](calls[:, 1:].astype(int), offset)
        points = geometry['projected'](windows, frame['origin'])
        frame['window_shape'] = points.shape[:-1]
        frame['vh_query'] = np.concatenate((frame['centers'], points.reshape(-1, 2)))
        print(day, 'replayed candidates and built common-axis query', len(calls), flush=True)
    sampler = runpy.run_path(str(old / 'measure_replay.py'))['import_sampler']()
    return phases, scene, sampler


def preflight(phases, scene, sampler, archive):
    assets = load(PUBLIC / 'west_grd_novelty/sources.json')
    plans = {}
    for day in DAYS:
        row = assets[day]
        asset, = row['groups'][-1]
        _, stamp, absolute, relative = sampler.product_identity(asset['product'])
        if (stamp, absolute, relative) != (day, row['absolute_orbit'], row['relative_orbit']):
            raise ValueError('Expected the admitted same-pass VH asset')
        asset = dict(**asset, date=day, relative_orbit=relative, flight_direction=row['orientation'])
        frame = scene[day]
        plans[day] = sampler.plan([asset], archive, frame['zone'], frame['vh_query'],
                                  per_asset_cap=sampler.MAX_ASSET_CAP, total_cap=MAX_LIMIT)
    aux = phases['historical']['coherence_public_bytes']
    projected = aux + sum(p.metadata_bytes + p.expected_range_bytes for p in plans.values())
    if projected <= PRIMARY_LIMIT:
        limit = PRIMARY_LIMIT
    else:
        limit = MAX_LIMIT
    feasible = projected <= limit and all(p.fits for p in plans.values())
    report = dict(status='planned' if feasible else 'measured_intake_materially_exceeds_cap',
                  default_limit_bytes=PRIMARY_LIMIT, effective_limit_bytes=limit,
                  upper_including_replay_coherence_bytes=projected, replay_coherence_bytes=aux,
                  plans={d: p.report(full_intervals=False) for d, p in plans.items()},
                  entire_candidate_queue=True, caches_written=False, formal_confirmation_scored=False)
    save(HERE / 'preflight.json', report)
    print(f'Exact up-front byte plan for both dates {projected:,} B, maximum {limit:,} B', flush=True)
    return plans if feasible else None, report


def paired(center, field):
    # Each measured pair carries identical relative cells for a given order and sign.
    common = np.isfinite(field).all(axis=2)
    eligible = (common.sum(axis=-1) >= MIN_SAMPLES) & np.isfinite(center[:, None, None])
    keep = common & eligible[..., None]
    peaks = np.where(keep[:, :, None], field, -np.inf).max(axis=(3, 4))
    delta = peaks - center[:, None, None]
    delta[~eligible.any(axis=-1)] = np.nan
    return eligible, delta


def choose(eligible, delta, order):
    supported = eligible[:, order].any(axis=(1, 2))
    peaks = np.where(np.isfinite(delta[:, order]), delta[:, order], -np.inf).max(axis=1)
    return supported, peaks


def count(role, select):
    return {name: int((role[select] == name).sum()) for name in ROLES}


def table(role, facility, ready, peak):
    true, rotated = (peak >= PEAK_DB).T
    out = {}
    for group, valid in (('all', np.ones(len(role), dtype=bool)), ('outside_facility_50m', ~facility),
                         ('inside_facility_50m', facility)):
        row = {}
        for name in ('all', *ROLES):
            use = valid & (role == name if name != 'all' else True)
            supported = use & ready
            delta = peak[supported, 0] - peak[supported, 1]
            if not np.isfinite(delta).all():
                raise ValueError('Matched support requires two finite directions')
            row[name] = dict(population=int(use.sum()), paired=int(supported.sum()),
                both_hit=int((supported & true & rotated).sum()), true_only=int((supported & true & ~rotated).sum()),
                rotation_only=int((supported & rotated & ~true).sum()), neither_hit=int((supported & ~true & ~rotated).sum()),
                true_above_by_3db=int((delta >= DIFFERENCE_DB).sum()),
                rotation_above_by_3db=int((delta <= -DIFFERENCE_DB).sum()),
                difference_within_3db=int((np.abs(delta) < DIFFERENCE_DB).sum()),
                median_true_minus_rotation_db=float(np.median(delta)) if len(delta) else None)
        out[group] = row
    return out


def audit(scene, phase, sampled):
    rank, cut, n, area = scene['scoring']
    compare = runpy.run_path(str(PUBLIC / 'west_residual_coherence/study.py'))['compare']
    rerun = {arm: {axis: {} for axis in AXES} for arm in ARMS}
    diagnostic = {}
    for day in DAYS:
        frame = scene[day]
        calls, role, grid = (frame[k] for k in ('calls', 'role', 'graph'))
        anchors = sampled[day][:len(calls)]
        field = sampled[day][len(calls):].reshape(frame['window_shape'])
        eligible, delta = paired(anchors, field)
        row = dict(measured_anchor_by_role=count(role, np.isfinite(anchors)), arms={})
        for arm, orders in ARMS.items():
            ready, peak = choose(eligible, delta, orders)
            branch = table(role, frame['facility'], ready, peak)
            unsupported = count(role, ~ready)
            row['arms'][arm] = dict(paired_counts=branch, outside_common_support_by_role=unsupported,
                                    unreached_billed_lower_bound=unsupported['explicit_nonship'] + unsupported['unmatched'])
            for index, axis in enumerate(AXES):
                active = ready & (peak[:, index] >= PEAK_DB)
                rerun[arm][axis][day] = grid.mark(calls[~active])
        diagnostic[day] = row
    snapshot = rank.engine.earlier_score.snapshot
    points = {}
    for arm, options in rerun.items():
        points[arm] = {}
        for axis, matches in options.items():
            result = snapshot(rank.engine.rank_inputs(matches), cut, n, area)
            identities = {day: compare(scene[day]['marks'], matches[day]) for day in DAYS}
            points[arm][axis] = dict(point=result, true_ship_identities=identities)
    if any(diagnostic[d]['measured_anchor_by_role']['explicit_nonship'] != phase['by_day'][d]['counts']['explicit_nonship']
           for d in DAYS):
        print('Some definite nonship centre powers were missing, see matched-support receipt', flush=True)
    return dict(baseline=phase['baseline'], by_day=diagnostic, rematched=points, peak_above_center_db=PEAK_DB,
                directional_difference_db=DIFFERENCE_DB, minimum_common_samples_per_sign=MIN_SAMPLES,
                newly_fitted_parameters=0, new_thresholds_selected=False, formal_confirmation_scored=False,
                historical_only=True)


def main(project, data, archive, sigma):
    phases, scene, sampler = prepare(project.resolve(), data.resolve())
    plans, report = preflight(phases, scene, sampler, archive)
    if plans is None:
        return
    sampled, receipts = {}, {}
    for day in DAYS:
        sampled[day], receipts[day] = sampler.measure(plans[day])
        print(day, 'finite VH samples', int(np.isfinite(sampled[day]).sum()),
              'bytes', sum(x['network_bytes'] for x in receipts[day]), flush=True)
    actual = report['replay_coherence_bytes'] + sum(x['network_bytes'] for d in DAYS for x in receipts[d])
    if actual > report['upper_including_replay_coherence_bytes']:
        raise ValueError('The measured byte count exceeded the exact preflight')
    analysis = audit(scene, phases['historical'], sampled)
    save(HERE / 'results.json', dict(**analysis, measured_receipts=receipts,
                                    accounted_network_bytes_including_replay=actual))
    if sigma:
        compare = runpy.run_path(str(HERE / 'sigma_compare.py'))['run_sigma']
        compare(scene, phases['historical'], sampled, plans, audit)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for argument in ('project', 'data', 'archive'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--sigma', action='store_true')
    args = parser.parse_args()
    main(args.project, args.data, args.archive, args.sigma)
