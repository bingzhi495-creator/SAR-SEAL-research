"""Verify analytic spectra, all blind map values, denominators and matching sign sensitivity."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from spectrum_grid import HERE,DAYS,read,dump,stats
from compare_population import measure,prior


def sign_bounds(rows):
    vessels=[r for r in rows if r['status']=='measured' and r['role']=='ship']
    structures=[r for r in rows if r['status']=='measured' and r['role']=='nonship']
    n,m=len(vessels),len(structures)
    valid=np.zeros((n,m),bool);win=np.zeros_like(valid)
    for i,a in enumerate(vessels):
        for j,b in enumerate(structures):
            valid[i,j]=a['swath']==b['swath'] and abs(a['power']-b['power'])<=1 and prior.equivalent_ratio(a['box'],b['box'])<=1.5
            win[i,j]=a['real']>b['real']
    rank=n+m+2;answers=[]
    for sign in (1,-1):
        cost=np.zeros((n,m+n),int);cost[:,:m]=np.where(valid,-rank+sign*win,rank)
        l,r=linear_sum_assignment(cost);take=r<m;l,r=l[take],r[take]
        assert valid[l,r].all()
        answers.append((len(l),int(win[l,r].sum())))
    assert answers[0][0]==answers[1][0]
    return dict(pairs=answers[0][0],min_ship_more_concentrated=answers[0][1],max_ship_more_concentrated=answers[1][1])


def main(data):
    raw=np.arange(32)
    tone=np.exp(2j*np.pi*5*raw/32);chirp=np.exp(-1j*np.pi*raw**2/32)
    vals=[]
    for a in (tone,chirp):
        _,f=stats(np.fft.fft(np.broadcast_to(a[:,None],(32,128)),axis=0,norm='ortho'))
        vals.append(float(f[5,64]))
    assert abs(vals[0]-1)<1e-12 and abs(vals[1])<1e-12 and np.allclose(abs(tone),abs(chirp))
    qa=read(HERE/'blind.json');stats_out=read(HERE/'results.json');out={}
    for day in DAYS:
        measured=0
        paths=list((data/HERE.name/day).glob('*.npz'))
        assert len(paths)==qa[day]['charts']
        for f in paths:
            with np.load(f) as z:
                v=z['values'];good=np.isfinite(v[0])
                assert v.shape==(4,128,128) and (np.isfinite(v)==good[None]).all()
                assert (v[[0,3]][:,good]>0).all() and (v[1:3,good]>=-1e-8).all() and (v[1:3,good]<=1+1e-8).all()
                measured+=int(good.sum())
        assert measured==qa[day]['sparse_sites']
        rows,ledger=measure(day,data);regions={}
        for scope,group in stats_out['dates'][day].items():
            subset=[p for p in rows if p['scope']==scope]
            bounds=sign_bounds(subset)
            orig=group['compared']['ship_nonship_size']
            assert bounds['pairs']==orig['pairs'] and bounds['min_ship_more_concentrated']<=orig['real']['positive']<=bounds['max_ship_more_concentrated']
            for k,t in group['population'].items():
                assert sum(t['status'].values())==t['total']==sum(t['confidence'].values())==sum(p['role']==k for p in subset)
                assert t['measured']==t['status'].get('measured',0)
                assert t['maximum_to_grid_m'] is None or t['maximum_to_grid_m']<=60
            assert ledger[scope]==group['water_sampling'] and ledger[scope]['closest_surviving_water_to_known_m']>600
            regions[scope]=bounds
        out[day]=dict(charts_checked=len(paths),valid_sites=measured,alternate_matching=regions)
    for scope,table in stats_out['later_same_date_pairs'].items():
        for k,p in table.items():
            q=[stats_out['dates'][d][scope]['compared'][k] for d in DAYS[1:]]
            assert sum(v['pairs'] for v in q)==p['pairs']
            assert all(sum(v[m]['positive'] for v in q)==p[m]['positive'] for m in ('real','phase','real_minus_phase'))
    dump(HERE/'verification.json',dict(matched_amplitude_analytic_tone_concentration=vals[0],
            matched_amplitude_analytic_flat_spectrum_chirp_concentration=vals[1],all_cache_values_and_paired_counts_checked=out,
            alternative_matching='Post hoc bounds on positive direction among all possible maximum-cardinality main 1 dB/size pairings, not a sampling confidence interval.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);main(p.parse_args().data)
