"""Audit physical support failures of fixed ordinary West complex VH windows."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json
import runpy

import numpy as np
import shapely


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ('20200824', '20200910')
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
WINDOWS = ((128, 33), (64, 33), (64, 17), (32, 17))
STEPS = tuple(product((-1, 0, 1), repeat=2))
ZERO = STEPS.index((0, 0))
STAGES = ('crop_geometry', 'time_axis', 'range_axis', 'both_raw_axes_same_crop',
          'full_focused_rectangle', 'full_parent_safe_mask', 'finite_complex_samples',
          'nonzero_each_row', 'nonzero_each_column', 'accepted')
GEOMETRY = ('author_polygon', 'inverse_inside_crop', 'polygon_inverse_disagree_any_crop',
            'inverse_finite_inside_polygon', 'inverse_closes_under_2m_inside_crop',
            'inverse_over_2m_inside_crop_any', 'official_geo_within_20m', 'official_geo_within_40m',
            'official_geo_over_40m_any_containing_crop')


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def crop_stage(raw, geo, time, distance, length, columns):
    n = len(time)
    out = np.zeros((n, len(STAGES)), dtype=bool)
    out[:, 0] = True  # The continuous geography gate precedes window construction.
    t = time[:, None] + np.arange(-length // 2, length // 2)
    x = distance[:, None] + np.arange(-(columns // 2), columns // 2 + 1)
    out[:, 1] = (t[:, 0] >= 0) & (t[:, -1] < len(raw))
    out[:, 2] = (x[:, 0] >= 0) & (x[:, -1] < raw.shape[1])
    both = out[:, 1] & out[:, 2]
    out[:, 3] = both
    ids = np.flatnonzero(both)
    t, x = t[ids, :, None], x[ids, None, :]
    row, col = geo.focused(t, x)
    focus = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
    rr = np.rint(row).astype(int) + geo.burst_row - 1
    cc = np.rint(col).astype(int) + geo.first_sample - 1
    valid_rows = (rr >= 0) & (rr < len(geo.first_valid))
    line = np.clip(rr, 0, len(geo.first_valid)-1)
    safe = valid_rows & (geo.first_valid[line] >= 0) & (cc >= geo.first_valid[line]) & (cc <= geo.last_valid[line])
    in_crop = focus.all(axis=(1, 2))
    licensed = (focus & safe).all(axis=(1, 2))
    np.testing.assert_array_equal(focus & safe, geo.valid(t, x))
    out[ids, 4] = in_crop
    out[ids, 5] = licensed
    raw_observed = raw[t[licensed], x[licensed]]
    used = ids[licensed]
    finite = np.isfinite(raw_observed).all(axis=(1, 2))
    each_row = (raw_observed != 0).any(axis=2).all(axis=1)
    each_col = (raw_observed != 0).any(axis=1).all(axis=1)
    out[used, 6] = finite
    out[used, 7] = finite & each_row
    out[used, 8] = finite & each_col
    out[used, 9] = finite & each_row & each_col
    return out


def process_chip(project, native, api, frame, raw, chart, swath):
    if 'support_flags' not in frame:
        size = len(frame['calls'])
        frame['support_flags'] = {(l, c): np.zeros((size, len(STEPS) if c == 17 else 1, len(STAGES)), dtype=bool)
                                  for l, c in WINDOWS}
        frame['geometry_flags'] = np.zeros((size, len(GEOMETRY)), dtype=bool)

    inverse, _, sensor = api[6:9]
    header = native['source_header'](project, chart, frame['product'], str(swath))
    directory = project / 'engineering_local' / 'safe_annotations'
    native['ordinary'](directory / frame['product'] / f'IW{swath}.xml')
    geo = sensor(header, directory, len(raw))[0]
    corners = np.column_stack(frame['forward'](geo.longitudes, geo.latitudes))
    middle = corners.mean(axis=0)
    ids = np.asarray(frame['tree'].query_ball_point(middle, np.linalg.norm(corners - middle, axis=1).max() + 100.), int)
    if not len(ids):
        return False
    xy = frame['centers'][ids]
    polygon = shapely.Polygon(corners)
    if not polygon.is_valid:
        raise ValueError('Publisher corners provide a non-simple footprint')
    inside_polygon = shapely.covers(polygon, shapely.points(xy))
    row, col = inverse(geo, frame['lat'][ids], frame['lon'][ids])
    finite = np.isfinite(row) & np.isfinite(col)
    inside = finite & (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
    lat0, lon0 = geo.geo(row, col)
    closed = np.linalg.norm(np.column_stack(frame['forward'](lon0, lat0)) - xy, axis=1)
    flags = frame['geometry_flags']
    flags[ids, :6] |= np.column_stack((inside_polygon, inside, inside_polygon ^ inside, inside_polygon & finite,
                                       inside & (closed <= 2.), inside & (closed > 2.)))
    if not inside.any():
        return False
    ids, row, col, xy = ids[inside], row[inside], col[inside], xy[inside]
    lat1, lon1 = geo.safe_geo(row, col)
    delta = np.linalg.norm(np.column_stack(frame['forward'](lon1, lat1)) - xy, axis=1)
    flags[ids, 6:] |= np.column_stack((delta <= 20., delta <= 40., np.isfinite(delta) & (delta > 40.)))
    t = np.floor(geo.pulse(row) + .5).astype(int)
    x = np.floor(col + .5).astype(int)
    passed = False
    for length, columns in WINDOWS:
        stage = frame['support_flags'][length, columns]
        offsets = STEPS if columns == 17 else ((0, 0),)
        for j, (dt, dx) in enumerate(offsets):
            got = crop_stage(raw, geo, t + dt, x + dx, length, columns)
            stage[ids, j, :] |= got
            passed |= got[:, -1].any()
    return bool(passed)


def role_count(roles, mask):
    return {name: int((mask & (roles == name)).sum()) for name in ROLES}


def reasons(stage):
    footprint, time, range_, joint, focus, safe, finite, row, col, okay = stage.T
    ans = {'outside_all_author_inverse_footprints': ~footprint,
           'time_and_range_truncation': footprint & ~time & ~range_,
           'time_truncation': footprint & ~time & range_,
           'range_truncation': footprint & time & ~range_,
           'no_same_crop_with_time_and_range': footprint & time & range_ & ~joint,
           'focused_crop_line_boundary': joint & ~focus,
           'parent_safe_mask': focus & ~safe,
           'nonfinite_complex_samples': safe & ~finite,
           'zero_row_or_column': finite & ~okay,
           'accepted': okay}
    if not np.column_stack(tuple(ans.values())).sum(axis=1).min(initial=1) == 1 or \
            not np.column_stack(tuple(ans.values())).sum(axis=1).max(initial=1) == 1:
        raise ValueError('Each candidate must have one first failing stage or valid support')
    # A row-only pass and a column-only pass in different crops cannot establish a complete window.
    zero = dict(zero_row_in_every_finite_crop=finite & ~row,
                zero_column_in_every_finite_crop=finite & ~col,
                no_crop_with_both_nonzero_axes=finite & row & col & ~okay)
    return ans, zero


def summarize(frame):
    role, site = frame['role'], frame['facility']
    by = lambda mask: role_count(role, mask)
    strata = {'all': np.ones(len(role), dtype=bool), 'facility_outside_50m': ~site, 'facility_inside_50m': site}
    result = {}
    for group, scope in strata.items():
        geometry = frame['geometry_flags']
        grouped = dict(by_role=by(scope), geometry={key: by(scope & geometry[:, i]) for i, key in enumerate(GEOMETRY)},
                       windows={})
        for length, columns in WINDOWS:
            stages = frame['support_flags'][length, columns]
            nominal = stages[:, ZERO if columns == 17 else 0]
            blocking, zero = reasons(nominal)
            window = {'stage_pass': {name: by(scope & nominal[:, i]) for i, name in enumerate(STAGES)},
                      'first_blocking': {name: by(scope & mask) for name, mask in blocking.items()},
                      'zero_structure_with_finite_samples': {name: by(scope & bit) for name, bit in zero.items()}}
            if columns == 17:
                accept = stages[..., -1]
                gained = accept & ~accept[:, ZERO, None]
                window['registered_offsets'] = {f't{t:+d}_r{x:+d}': dict(
                    accepted=by(scope & accept[:, j]), gained_from_center=by(scope & gained[:, j]),
                    lost_from_center=by(scope & accept[:, ZERO] & ~accept[:, j])) for j, (t, x) in enumerate(STEPS)}
                for tag, indexes in (('any_time_shift', [i for i, (t, x) in enumerate(STEPS) if t and not x]),
                                     ('any_range_shift', [i for i, (t, x) in enumerate(STEPS) if x and not t]),
                                     ('any_diagonal_shift', [i for i, (t, x) in enumerate(STEPS) if t and x]),
                                     ('any_registered_shift', [i for i in range(len(STEPS)) if i != ZERO])):
                    window[tag] = by(scope & gained[:, indexes].any(axis=1))
            grouped['windows'][f'{length}x{columns}'] = window
        result[group] = grouped
    return result


def run(project, data):
    relative = runpy.run_path(str(PUBLIC / 'west_mixed_relative_doppler/study.py'))
    history, scene, native, api = relative['prepare'](project, data)
    with patch.dict(relative['stream'].__globals__, {'process_chip': process_chip}):
        receipt = relative['stream'](project, data, scene, native, api)
    prior = read(PUBLIC / 'west_mixed_short_spectral/waveform_support.json')['by_day']
    results = {}
    for day in DAYS:
        results[day] = summarize(scene[day])
        for length in (128, 64):
            got = results[day]['all']['windows'][f'{length}x33']['stage_pass']['accepted']
            if got != prior[day][f'full{length}']:
                raise ValueError(f'Exact prior {length}x33 support disagreed on {day}')
        print(day, 'ordinary primary window support reproduced for both lengths', flush=True)
    return dict(baseline=history['baseline'], by_day=results, public_waveform_read=receipt,
                role_used_for_selection=False, classified_or_rescored_candidates=0,
                formal_confirmation_scored=False, vv_crosscheck_executed=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    save(HERE / 'results.json', run(args.project.resolve(), args.data.resolve()))
