"""Compare two Nightfire catalog pairs using an existing July operating point."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / 'west_thermal_flare_history'
sys.path.insert(0, str(PRIOR))
import measure as thermal

sys.path.insert(0, str(PUBLIC / 'west_budget_recovery'))
from replay import SCOPES, checks, scene_for, snapshot, turnover

CATALOGUES = {'original_2017_2018': (2017, 2018), 'retrospective_2019_2020': (2019, 2020)}
THERMAL_SOURCES = {
    2019: ('VIIRS_Global_flaring_d.7_slope_0.029353_2019_web_v20201114.xlsx', 'flare upstream',
           'Detection freq.', 'Clear obs.', 'BCM 2019'),
    2020: ('VIIRS_Global_flaring_d.7_slope_0.029353_2020_web_v1.xlsx', 'flare upstream',
           'Detection frequency 2020', 'Clear Obs.', 'BCM 2020'),
}
thermal.WORKBOOKS = {**thermal.WORKBOOKS, **THERMAL_SOURCES}
thermal.LIMIT = 1_800_000


def collect(data):
    scenes = {}
    for day in thermal.audit.DAYS:
        calls = thermal.original(data, day, 'full')
        scenes[day] = {
            'origin': thermal.audit.origin(data, day, calls),
            'full': thermal.masks(data, day, 'full'),
            'sub': thermal.masks(data, day, 'sub'),
            'calls': {'full': calls, 'sub': thermal.original(data, day, 'sub')},
        }
    bounds = thermal.bounds(scenes)
    with ThreadPoolExecutor(max_workers=4) as pool:
        yearly = dict(zip(thermal.WORKBOOKS,
                          pool.map(lambda year: thermal.source(year, bounds), thermal.WORKBOOKS), strict=True))
    assert [yearly[year][1]['bytes'] for year in (2019, 2020)] == [1699216, 1180535]
    sides, overviews = {}, {}
    for name, (first, second) in CATALOGUES.items():
        old, new = yearly[first], yearly[second]
        sites, distances = thermal.recurrent(old[0], new[0])
        sides[name] = sites
        overviews[name] = thermal.overview(scenes, sites, distances, {first: old[1], second: new[1]})
    _, shifts = thermal.recurrent(*sides.values())
    original_coverage = thermal.audit.read(PRIOR / 'coverage.json')
    repeated_original = json.loads(json.dumps(overviews['original_2017_2018']))
    # HTTP metadata can change outside the pinned digest of the source artifacts.
    for row in original_coverage['years'].values():
        row.pop('http_last_modified')
    for row in repeated_original['years'].values():
        row.pop('http_last_modified')
    assert repeated_original == original_coverage
    return scenes, sides, {'catalogues': overviews, 'original_coverage_exact_apart_from_http_date': True,
                           'retained_sites_between_anchor_sets_750m': len(shifts),
                           'cross_anchor_distance_m_quartiles': (
                               np.round(np.percentile(shifts, (0, 25, 50, 75, 100)), 6).tolist()
                               if len(shifts) else None)}


def run_scope(scope, scenes, sites, coverage, truth, official, cut):
    area, ships = SCOPES[scope]
    banks, all_calls, gates = {}, {}, {}
    for day, raw in scenes.items():
        origin = raw['origin']
        calls = raw['calls'][scope]
        banks[day] = scene_for(calls, truth[day][scope], origin)
        calls = calls[calls[:, 0] >= cut]
        all_calls[day] = calls
        on_mask, common, nearest = thermal.queries(calls, origin, raw[scope], sites)
        rc = calls[:, 1:3].astype(int)
        for direction, shift in thermal.SHIFTS_RC.items():
            coords = thermal.audit.points(np.column_stack((calls[:, 0], rc + shift)), origin)
            if len(sites):
                np.testing.assert_allclose(cdist(coords, sites).min(axis=1), nearest[direction],
                                           atol=1e-9, rtol=0)
        gates[day] = {radius: dict(all_current=on_mask & (nearest['current'] <= radius),
                                   **{f'common_{key}': common & (values <= radius)
                                      for key, values in nearest.items()})
                      for radius in thermal.DISTANCE_M}
    assert sum(len(scene.ship_ids) for scene in banks.values()) == ships
    old_rows = {day: banks[day].mark(calls) for day, calls in all_calls.items()}
    old, old_selected = snapshot(old_rows, banks, cut)
    assert (old['tp'], old['fp']) == {'full': (136, 631), 'sub': (27, 59)}[scope]
    for day, calls in all_calls.items():
        checks(official, banks[day], calls, old['days'][day]['role_counts'], cut)
    out = {'area_km2': area, 'ship_references': ships, 'baseline': old, 'gates': {}}
    for radius in thermal.DISTANCE_M:
        groups = out['gates'][radius] = {}
        for mode in gates[thermal.audit.DAYS[0]][radius]:
            kept, marked, removed = {}, {}, {}
            for day, calls in all_calls.items():
                gate = gates[day][radius][mode]
                kept[day] = calls[~gate]
                marked[day] = banks[day].mark(kept[day])
                removed_ids = {banks[day].order[tuple(row[1:])] for row in calls[gate]}
                removed[day] = dict(Counter(role for _, role, _, idx in old_rows[day] if idx in removed_ids))
                visible = coverage['scenes'][day][scope]['populations']['fixed_high']
                known_removed = (visible['current_query_hits'][radius] if mode == 'all_current'
                                 else visible['common_support_hits'][radius][mode[7:]])
                assert gate.sum() == known_removed == sum(removed[day].values())
            summary, selected = snapshot(marked, banks, cut)
            for day, calls in kept.items():
                checks(official, banks[day], calls, summary['days'][day]['role_counts'], cut)
            combined = Counter()
            for counts in removed.values():
                combined.update(counts)
            groups[mode] = dict(point=summary, baseline_rows_suppressed=dict(combined),
                                baseline_rows_suppressed_by_day=removed,
                                identity_turnover=turnover(old_selected, selected, banks))
    return out


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main(phase, data, project):
    protocol = (HERE / 'PROTOCOL_ZH.md').read_bytes()
    assert '固定工作点回放'.encode() in protocol
    scenes, sites, coverage = collect(data)
    target = HERE / 'coverage.json'
    if phase == 'coverage':
        save(target, coverage)
        return
    comparison = json.loads(json.dumps(coverage))
    expected = thermal.audit.ordinary(target).read_bytes()
    assert comparison == json.loads(expected)
    cal = thermal.audit.read(PUBLIC / 'rd_area_tail_calibration' / 'thresholds.json')
    cut = cal['locks']['ordinary']['cal_recall80']
    assert cut == thermal.audit.ORIG_CUT
    truth = {day: thermal.audit.references(project, data, day, item['origin'])
             for day, item in scenes.items()}
    sys.path.insert(0, str(project))
    from score_ground import mark_scene
    output = {name: {scope: run_scope(scope, scenes, anchors, coverage['catalogues'][name], truth, mark_scene, cut)
                     for scope in SCOPES} for name, anchors in sites.items()}
    old_score = thermal.audit.read(PRIOR / 'replay.json')['scopes']
    assert json.loads(json.dumps(output['original_2017_2018'])) == old_score
    save(HERE / 'replay.json', {
        'protocol_sha256': sha256(protocol).hexdigest(), 'coverage_sha256': sha256(expected).hexdigest(),
        'frozen_july_cut': cut, 'all_original_scores_exact': True, 'independent_scorer_checked': True,
        'formal_confirmation_scored': False, 'sites_from_after_development': True, 'comparison': output,
    })


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('coverage', 'replay'))
    cli.add_argument('data', type=Path)
    cli.add_argument('project', type=Path)
    args = cli.parse_args()
    main(args.phase, args.data, args.project)
