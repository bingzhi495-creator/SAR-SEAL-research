"""Brute-force July cutoff selection and check individual-ship overlap as anonymous counts."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree
from select_fusion import HERE,SOURCE,ARMS,GRID,EARLY,LATER,get,put,scan,adapt,retained,split,tag,fuse,rows_for,reference_sets
from evaluate import xyz


def all_prefixes(rows,ships,area):
    rows=sorted(rows,key=lambda r:-r[0])
    a=np.array([s for s,_,_ in rows]);role=np.array([k for _,k,_ in rows])
    end=np.flatnonzero(np.r_[a[1:]!=a[:-1],True])
    tp=np.cumsum(role=='tp')[end];fp=np.cumsum(np.isin(role,('duplicate','unmatched','explicit_nonship')))[end]
    strict=(tp>0)&(10*tp>=9*(tp+fp))&(1000*fp<=area)
    high=5*tp>=4*ships
    return a[end],tp,fp,strict,high


def hitset(data,day,scope,strength,cut,refs,aff,inv):
    bank='external' if scope.startswith('external') else 'full'
    with np.load(data/SOURCE.name/f'{day}_vh_{bank}.npz') as f:
        score=fuse(f,'labelled',strength)
        ids=np.flatnonzero(score>=cut)
        ids=ids[np.argsort(-score[ids],kind='stable')]
        coords=f['coords'][ids]
    calls=xyz(np.column_stack((score[ids],coords)),inv,aff)
    tree=cKDTree([p for _,p in refs]);used=set()
    for _,point,_ in calls:
        possible=[j for j in tree.query_ball_point(point,200) if refs[j][0]=='ship' and j not in used]
        if possible:used.add(min(possible,key=lambda j:(np.linalg.norm(refs[j][1]-point),j)))
    return used


def main(data):
    scan.geolibs()
    cfg=get(HERE/'locks.json');aggregate={};n=0;area=0.
    for day in EARLY:
        _,entries,aff,inv=adapt.read_truth(day,data)
        rr=retained(entries,data/'dense_polar_channels'/day)
        refs=[(k,p) for k,p,r,c in rr if split(day,r,c)=='cal' and adapt.inside(r,c)]
        sets=rows_for(data,day,'full',refs,aff,inv,[(arm,lam) for arm in ARMS for lam in GRID])
        for k,l in sets.items():aggregate.setdefault(k,[]).extend(l)
        n+=sum(k=='ship' for k,_ in refs);area+=get(SOURCE/'thresholds_vh.json')['by_day'][day]['area_km2']
    checked={}
    for arm in ARMS:
        candidates={'strict':[],'recall80':[]}
        for lam in GRID:
            score,tp,fp,st,r80=all_prefixes(aggregate[tag(arm,lam)],n,area)
            for i in np.flatnonzero(st):candidates['strict'].append((-int(tp[i]),int(fp[i]),lam,-score[i]))
            for i in np.flatnonzero(r80):candidates['recall80'].append((int(fp[i]),lam,-score[i]))
        checked[arm]={}
        for pol,choices in candidates.items():
            win=min(choices) if choices else None
            chosen=cfg['by_arm'][arm][pol]
            assert (win[-2],-win[-1])==(chosen['strength'],chosen['threshold']) if win else chosen['threshold'] is None
            checked[arm][pol]=len(choices)
    true=cfg['by_arm']['labelled']['recall80']
    rawcut=get(SOURCE/'thresholds_vh.json')['locks']['baseline']['cal_recall80']
    overlap={}
    for day in LATER:
        refs,aff,inv=reference_sets(day,data)
        scope_values={}
        for scope in ('full_supported','external_supported'):
            pop=refs[scope][0]
            base=hitset(data,day,scope,0.,rawcut,pop,aff,inv)
            chosen=hitset(data,day,scope,true['strength'],true['threshold'],pop,aff,inv)
            out=get(HERE/f'metrics_{day}.json')[scope]['models']
            assert len(chosen)==out[tag('labelled',true['strength'])]['locked']['selected_labelled_recall80']['tp']
            assert len(base)==out['baseline']['locked']['cal_recall80']['tp']
            scope_values[scope]=dict(both=len(base&chosen),only_fused=len(chosen-base),only_baseline=len(base-chosen))
        overlap[day]=scope_values
    record=get(HERE/'verification.json')
    record.update(july_all_prefix_choices_checked=checked,
                  overlap_at_actual_july_80_cutoffs=overlap,
                  fallback_selected_cutoff_in_raw_logit=float(-np.log(np.expm1(-true['threshold']))) if true['strength'] else true['threshold'])
    put('verification.json',record)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);main(p.parse_args().data)
