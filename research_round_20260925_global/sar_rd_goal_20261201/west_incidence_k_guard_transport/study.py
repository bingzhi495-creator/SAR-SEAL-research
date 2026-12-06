"""Compare true and misplaced incidence weights on a frozen narrow K RD gate."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import RegularGridInterpolator


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = PUBLIC / 'west_existing_gate_stack'
FILES = ('lock.json', 'results.json')
EARLY = ('20200719', '20200724')
WIDTHS = (0., .25, .5, 1., 2., 4., 8.)
DIAGNOSTIC_WIDTHS = (1., 2., 4.)
ARMS = ('uniform', 'true_angle', 'misplaced_angle')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def add_angle_control(angle, statistic, region):
    eligible = np.isfinite(angle) & np.isfinite(statistic)
    common = np.zeros(len(angle), dtype=bool)
    moved = np.full(len(angle), np.nan)
    for band in np.unique(region[eligible]):
        indices = np.flatnonzero(eligible & (region == band))
        order = indices[np.argsort(statistic[indices], kind='stable')]
        for group in np.array_split(order, 5):
            if len(group) >= 2:
                donor = np.roll(group, len(group) // 2)
                moved[group] = angle[donor]
                common[group] = True
    return moved, common


def matched_cut(priority, count):
    measured = np.flatnonzero(np.isfinite(priority))
    assert 0 <= count <= len(measured)
    order = measured[np.argsort(priority[measured], kind='stable')]
    chosen = np.zeros(len(priority), dtype=bool)
    chosen[order[:count]] = True
    return chosen


def load_geometry(info, raster, data):
    product = info['product']
    url = raster['public_asset'](info['source'], product, 'annotation/iw-vh.xml')
    known_roots = ('west_grd_tile_recovery', 'west_grd_novelty', 'west_current_grd_support',
                   'west_grd_polar_contrast', 'west_grd_polar_expanded', 'west_grd_wake_context')
    payload = None
    for folder in known_roots:
        path = raster['ordinary_file'](data / folder / product / 'vh.xml')
        if path and 0 < path.stat().st_size <= raster['ANNOTATION_LIMIT']:
            candidate = path.read_bytes()
            if sha256(candidate).hexdigest() == info['annotation_sha256']:
                payload = candidate
                break
    if payload is None:
        with raster['urlopen'](raster['Request'](url), timeout=24) as response:
            if response.status != 200 or response.geturl() != url:
                raise ValueError('Unexpected public annotation response')
            payload = response.read(raster['ANNOTATION_LIMIT'] + 1)
    assert 0 < len(payload) <= raster['ANNOTATION_LIMIT']
    assert sha256(payload).hexdigest() == info['annotation_sha256']
    grid = raster['RasterGeometry'](payload)
    root = ET.fromstring(payload)
    records = np.asarray(sorted((int(p.findtext('line')), int(p.findtext('pixel')),
                                 float(p.findtext('incidenceAngle')))
                                 for p in root.findall('.//geolocationGridPoint')))
    yy, xx = np.meshgrid(grid.rows, grid.cols, indexing='ij')
    np.testing.assert_array_equal(records[:, :2], np.column_stack((yy.ravel(), xx.ravel())))
    fit = RegularGridInterpolator((grid.rows, grid.cols), records[:, 2].reshape(yy.shape), bounds_error=False)
    return grid, fit


def read_angles(data, day, selected, all_rows, geometry, raster, reference, ordinary):
    all_calls, zone, origin = geometry
    np.testing.assert_array_equal(all_calls, all_rows)
    key = 'calibration' if day in EARLY else 'full_supported'
    with np.load(ordinary(data / 'coastal_working_point' / f'{day}_{key}.npz'), allow_pickle=False) as store:
        np.testing.assert_array_equal(store['score'], all_rows[:, 0])
        np.testing.assert_array_equal(store['coordinates'], all_rows[:, 1:])
        region = store['band'][selected]
    range_grid, fit = load_geometry(reference, raster, data)
    rr, cc = all_rows[selected, 1:].T
    xy = origin + 20. * np.column_stack((cc + .5, -rr - .5))
    rc = range_grid.pixel(raster['inverse_utm'](xy, zone))
    return fit(rc), region


def prepare(rank, frames, cut, data, project, geo, raster, transfer, recorded, narrow_cut):
    setups, notes = {}, {}
    for day, (graph, values, flags) in frames.items():
        original, stacked = values['original'], values['stacked']
        selected = (stacked[:, 0] >= cut) & ~flags['either']
        rows = stacked[selected]
        original_high = original[:, 0] >= rank.CUT
        measure, evidence = transfer['measure'](rank, data, day, ('full',))
        entire, high, physical = measure['full']
        np.testing.assert_array_equal(entire, original)
        np.testing.assert_array_equal(high, original[original_high])
        measured = np.full(len(original), np.nan)
        column = transfer['ARM_NAMES'].index('joshi_k')
        measured[original_high] = np.where(np.isfinite(physical).all(1), physical[:, column], np.nan)
        np.testing.assert_array_equal(np.isfinite(measured) & (measured < narrow_cut), flags['narrow'])
        statistic = measured[selected]
        if np.isfinite(statistic).any():
            angle, region = read_angles(data, day, selected, original,
                                        geo(data, project, day, 'full'), raster, recorded[day],
                                        rank.engine.audit.ordinary)
        else:
            angle = np.full(len(statistic), np.nan)
            region = np.zeros(len(statistic), dtype=int)
        moved, common = add_angle_control(angle, statistic, region)
        weights = lambda values: 1. + np.clip((37.5 - values) / 8.5, -.8, .8)
        margin = statistic - narrow_cut
        margin[~common] = np.nan
        priorities = dict(uniform=margin, true_angle=margin / weights(angle),
                          misplaced_angle=margin / weights(moved))
        for priority in priorities.values():
            np.testing.assert_array_equal(np.isfinite(priority), common)
        baseline = graph.mark(rows)
        row_ids = [graph.order[tuple(row[1:])] for row in rows]
        labels = {i: role for _, role, _, i in baseline}
        roles = np.array([labels[x] for x in row_ids])
        count = lambda values: dict(sorted(Counter(values).items()))
        oracle = common & np.isin(roles, ['explicit_nonship', 'unmatched'])
        assert all(not graph.neighbors[row_ids[i]][0] for i in np.flatnonzero(oracle))
        notes[day] = dict(k_measured=int(np.isfinite(statistic).sum()),
                          joint_measured=int((np.isfinite(statistic) & np.isfinite(angle)).sum()),
                          common_tally=count(roles[common]), all_tally=count(roles),
                          k_measurement=evidence, angle_sha256=recorded[day]['annotation_sha256']
                          if np.isfinite(statistic).any() else None)
        setups[day] = (graph, rows, priorities, oracle)
    return setups, notes


def evaluate(rank, stages, arms, amount, cut, n, area, baseline, *, equal_count=False):
    all_marks, removed = {}, {}
    for day, (graph, rows, priorities, oracle) in stages.items():
        if arms == 'ideal_supported':
            reject = oracle
        elif equal_count:
            reject = matched_cut(priorities[arms], int(np.count_nonzero(priorities['true_angle'] < amount)))
        else:
            reject = priorities[arms] < amount
        ranked = graph.mark(rows[~reject])
        identities = lambda marks: {key for _, role, key, _ in marks if role == 'tp'}
        before, after = identities(baseline[day]), identities(ranked)
        removed[day] = dict(rows=int(reject.sum()), lost=len(before - after), gained=len(after - before))
        all_marks[day] = ranked
    point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(all_marks), cut, n, area)
    return dict(point=point, changes=removed, amount=amount)


def run(data, project, out):
    stack = runpy.run_path(str(STACK / 'study.py'))
    geometry = {}
    original_narrow_cut = read(PUBLIC / 'west_rd_guard_transfer' / 'lock.json')['locked_full_veto']['joshi_k']['cut']

    def observe(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        if early:
            geometry['geo'] = runpy.run_path(str(PUBLIC / 'west_grd_novelty' / 'source_candidates.py'))['candidates']
            geometry['raster'] = runpy.run_path(str(PUBLIC / 'west_grd_novelty' / 'raster.py'))
            geometry['transfer'] = runpy.run_path(str(PUBLIC / 'west_rd_guard_transfer' / 'transfer.py'))
        else:
            assert (out / FILES[0]).is_file()
        registered = read(PUBLIC / 'west_incidence_strata' / FILES[not early])['geometry']
        path = out / FILES[not early]
        cut = cuts['stacked']
        setups, support = prepare(rank, frames, cut, data, project, **geometry,
                                  recorded=registered, narrow_cut=original_narrow_cut)
        baseline = {d: item[0].mark(item[1]) for d, item in setups.items()}

        def eval_arm(name, width, **options):
            return evaluate(rank, setups, name, width, cut, n, area, baseline, **options)

        frozen = eval_arm('uniform', 0.)
        inherited = read(STACK / path.name)
        expected = inherited['bases' if early else 'views']['stacked']['variants']['either']['point']
        assert frozen['point'] == expected and all(c['rows'] == 0 for c in frozen['changes'].values())
        info = dict(frozen=frozen, support=support, protocol_sha256=digest(HERE / 'PROTOCOL_ZH.md'),
                    same_emission_threshold=cut, original_k_threshold=original_narrow_cut,
                    formal_confirmation_scored=False)
        if early:
            trials = {arm: [eval_arm(arm, amount) for amount in WIDTHS] for arm in ARMS}
            chosen = {arm: min((t for t in values if not any(r['lost'] for r in t['changes'].values())),
                               key=lambda t: (t['point']['fp'], t['amount'])) for arm, values in trials.items()}
            info.update(trials=trials, selected=chosen, late_read_before_lock=False)
        else:
            locked = out / FILES[0]
            earlier = read(locked)['selected']
            chosen = {arm: eval_arm(arm, value['amount']) for arm, value in earlier.items()}
            info.update(selected=chosen, lock_sha256=digest(locked),
                        fixed_amplitude={str(a): {arm: eval_arm(arm, a) for arm in ARMS}
                                         for a in DIAGNOSTIC_WIDTHS},
                        fixed_rejection_count={str(a): {arm: eval_arm(arm, a, equal_count=True)
                                                       for arm in ARMS} for a in DIAGNOSTIC_WIDTHS},
                        supported_upper_bound=eval_arm('ideal_supported', 0.))
            assert info['supported_upper_bound']['point']['tp'] == frozen['point']['tp']
        rank.engine.save(path, info)
        print(phase, {arm: (v['amount'], v['point']['tp'], v['point']['fp'])
                      for arm, v in chosen.items()}, flush=True)

    with TemporaryDirectory(prefix='west_incidence_k_parent_', dir=out) as scratch:
        stage_path = Path(scratch)
        stack['run'](project, data, stage_path, observer=observe)
        for name in FILES:
            assert (stage_path / name).read_bytes() == (STACK / name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('project', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    assert all((HERE / name).exists() == args.verify for name in FILES)
    with TemporaryDirectory(prefix='west_incidence_k_', dir=args.data) as scratch:
        out = Path(scratch)
        run(args.data, args.project, out)
        for name in FILES:
            if args.verify:
                assert (out / name).read_bytes() == (HERE / name).read_bytes(), name
            else:
                (out / name).replace(HERE / name)
    if args.verify:
        verification = dict(byte_exact={name: digest(HERE / name) for name in FILES},
                            formal_confirmation_scored=False)
        (HERE / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
