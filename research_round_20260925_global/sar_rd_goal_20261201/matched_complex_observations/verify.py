"""Independent bounds over maximum-cardinality power/size matchings and blind-cache verification."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from blind import DAYS, HERE, dump, read
from sample import sample


def extreme_win_bounds(rows):
    """Find min/max possible aligned ship-higher signs over all maximum-cardinality matches."""
    ships = [r for r in rows if r['status']=='measured' and r['role']=='ship']
    other = [r for r in rows if r['status']=='measured' and r['role']=='nonship']
    n, m = len(ships), len(other)
    possible = np.zeros((n,m),dtype=bool)
    higher = np.zeros_like(possible)
    for i, a in enumerate(ships):
        for j, b in enumerate(other):
            if a['swath'] != b['swath'] or not a['box'] or not b['box']:
                continue
            if max(a['box'],b['box']) > 1.5*min(a['box'],b['box']):
                continue
            if max(abs(a[k]-b[k]) for k in ('vv','vh')) > 1:
                continue
            possible[i,j] = True
            higher[i,j] = a['real'] > b['real']
    count = []
    wins = []
    rank = n+m+2
    for sense in (1,-1):
        # Zero-valued dummy columns allow unpaired ships. An admissible edge is always preferable,
        # and one extra edge dominates any attainable total difference in sign count.
        costs = np.zeros((n,m+n),dtype=int)
        costs[:,:m] = np.where(possible,-rank + sense*higher,rank)
        ii,jj = linear_sum_assignment(costs)
        ii,jj = ii[jj<m],jj[jj<m]
        assert possible[ii,jj].all()
        count.append(len(ii))
        wins.append(int(higher[ii,jj].sum()))
    assert count[0]==count[1] and wins[0]<=wins[1]
    return dict(max_pairs=count[0],min_ship_higher=wins[0],max_ship_higher=wins[1])


def main(data):
    blind = read(HERE/'blind_grid.json')
    aggregate = read(HERE/'results.json')
    fields = ['real','shift','phase','real_minus_shift','real_minus_phase']
    verification = {}
    for day in DAYS:
        q=blind[day]
        files = list((data/HERE.name/day).glob('*.npz'))
        assert len(files)==q['charts']==q['direct_checks']
        assert all(q['admitted_swaths'].values()) and set(q['admitted_swaths'])=={'1','2','3'}
        assert q['reference_rows_read']==0 and q['max_direct_moment_relative_error']<1e-10
        assert q['max_phase_control_power_relative_error']<1e-12
        assert all(c['fixed_locations']==49 and max(c['max_rel_to_peak_vv_vh'])<=.001 for c in q['swath_reference_checks'].values())
        valid=0
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                v=z['values']
                assert v.shape==(5,128,128)
                support=np.isfinite(v[0])
                assert (np.isfinite(v)==support[None]).all()
                assert (v[:2,support]>0).all() and (v[2:,support]>=0).all() and (v[2:,support]<=1+1e-6).all()
                valid+=int(support.sum())
        assert valid==q['valid_sparse_sites']
        groups=defaultdict(list)
        for row in sample(day,data,q):
            groups[row['scope']].append(row)
        sub={}
        for scope,values in groups.items():
            a=aggregate['by_day'][day][scope]
            low_count=0
            for role,roles in a['reference'].items():
                assert roles['total']==sum(roles['status'].values())==sum(roles['confidence'].values())
                assert roles['total']==sum(r['role']==role for r in values)
                if role=='uncertain':
                    low_count = roles['confidence'].get('LOW',0)
            distance=a['reference_to_blind_grid_median_max_m']
            assert distance is None or 0<=distance[0]<=distance[1]<=60
            opt=extreme_win_bounds(values)
            opt['measured_events']=sum(r['status']=='measured' for r in values)
            opt['source_events']=len(values)
            opt['low_confidence_in_denominator']=low_count
            main_match=a['matching']['one_db_size']
            assert opt['max_pairs']==main_match['pairs'] and opt['min_ship_higher']<=main_match['real']['ship_higher']<=opt['max_ship_higher']
            for match in a['matching'].values():
                assert match['pairs']<=min(match['ships_with_any_partner'],match['nonships_with_any_partner'])
                assert all(0<=match[k]['ship_higher']<=match['pairs'] for k in fields)
            sub[scope]=opt
        verification[day]=dict(checked_cache_files=len(files),valid_sparse_sites=valid,by_scope=sub)
    for scope,pool in aggregate['later_pooled'].items():
        for k,v in pool.items():
            by=[aggregate['by_day'][day][scope]['matching'][k] for day in DAYS[1:]]
            assert v['pairs']==sum(x['pairs'] for x in by)
            assert all(v[g]['ship_higher']==sum(x[g]['ship_higher'] for x in by) for g in fields)
    dump(HERE/'verification.json',dict(passed=True,checks=verification,
        alternate_matching='Post hoc bounds across every maximum-cardinality same-day, same-domain, same-beam, 1 dB both powers and box scale ratio <=1.5 admissible pairing; ignores continuous power-distance tie-break; not a new classifier.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    main(parser.parse_args().data)
