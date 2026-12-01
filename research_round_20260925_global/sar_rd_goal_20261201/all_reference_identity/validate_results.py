"""Independently check candidate membership, logits, conditional ranks and operating points."""
from collections import defaultdict
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from run import HERE,OLD,ARMS,EARLY,LATER,get,put,audit,evaluate_heads


def binary_rank(y,s):
    y=np.asarray(y,bool);s=np.asarray(s)
    n=y.sum();m=(~y).sum()
    if not (n and m):return None
    ranks=rankdata(s)
    return float((ranks[y].sum()-n*(n+1)/2)/(n*m))


def average_precision(y,s):
    y=np.asarray(y);s=np.asarray(s)
    order=np.argsort(-s,kind='stable')
    so=s[order];yo=y[order];ends=np.flatnonzero(np.r_[so[1:]!=so[:-1],True])
    tp=np.cumsum(yo)[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(1+ends))/y.sum())


def main(data):
    cache=data/HERE.name
    q=np.load(cache/'linear.npz')
    cond=get(HERE/'conditional.json')
    locks=hashlib.sha256((HERE/'thresholds.json').read_bytes()).hexdigest()
    pooled=get(HERE/'pooled.json')
    conditional=defaultdict(list);candidate_roles=defaultdict(list);max_delta=0.;lines=0
    for day in (*EARLY,*LATER):
        early=day in EARLY
        if not early:
            scopes,aff,inv=evaluate_heads.reference_sets(day,data)
            assert locks==get(HERE/f'scores_{day}.json')['july_locks_sha256']
        with np.load(cache/f'{day}_features.npz') as f:
            for scope in (('full',) if early else ('full','sub')):
                suffix='' if scope=='full' else '_sub'
                scope_key='full_supported' if scope=='full' else 'external_supported'
                with np.load(data/OLD.name/f'{day}{suffix}_calls.npz') as parent:
                    old=parent['ordinary']
                if not early:
                    marks=evaluate_heads.mark(old,scopes[scope_key][0],aff,inv)
                    assert np.array_equal([s for s,_ in marks],old[:,0])
                    roles=np.array([k for _,k in marks])
                with np.load(cache/f'{day}{suffix}_calls.npz') as mem:
                    assert np.array_equal(old,mem['ordinary'])
                    for arm in ARMS:
                        # Reconstruct each candidate row from the original positions and independent fusion evaluation.
                        dims=slice(24,26) if arm=='power' else slice(24)
                        features=f[scope+'_features'][:,dims]
                        ids=((features-q['mean'][dims])/q['sd'][dims])@q[arm+'_coef']+q[arm+'_b'][0]
                        actual=mem[arm];loc=np.lexsort((actual[:,2],actual[:,1]));base=np.lexsort((old[:,2],old[:,1]))
                        assert np.array_equal(actual[loc,1:],old[base,1:])
                        expected=-np.logaddexp(0,-old[:,0])-np.logaddexp(0,-ids)
                        delta=np.max(np.abs(actual[loc,0]-expected[base]))
                        max_delta=max(max_delta,float(delta));lines+=len(old);assert delta<1e-11
                        if not early:
                            select=roles=='tp';reject=roles=='explicit_nonship'
                            keep=(select|reject)
                            for d in (day,'pooled'):
                                candidate_roles[d,scope_key,arm].append((select[keep],ids[keep]))
                            rr=f['role'];m=np.ones(len(rr),bool) if scope=='full' else f['isolated']
                            u=(f['refs'][:,dims]-q['mean'][dims])/q['sd'][dims]
                            s=u@q[arm+'_coef']+q[arm+'_b'][0]
                            for d in (day,'pooled'):conditional[d,scope_key,arm].append((rr[m],s[m]))
    candidate={}
    for (d,scope,k),blocks in conditional.items():
        truth,scores=(np.concatenate(v) for v in zip(*blocks))
        b=cond[d][scope][k]
        assert abs(b['ap']-average_precision(truth,scores))<1e-12 and abs(b['auroc']-binary_rank(truth,scores))<1e-12
        yy,ss=(np.concatenate(v) for v in zip(*candidate_roles[d,scope,k]))
        candidate.setdefault(d,{}).setdefault(scope,{})[k]=dict(tp=int(yy.sum()),explicit_nonship=int((~yy).sum()),
            identity_auroc=binary_rank(yy,ss),identity_ap=average_precision(yy,ss),baseline_ap=float(yy.mean()))
    for name,scope in pooled.items():
        for arm,rec in scope['models'].items():
            for k,met in rec['locked'].items():
                if met is None:continue
                counts=met['breakdown']
                assert met['tp']==counts.get('tp',0) and met['fp']==sum(counts.get(v,0) for v in ('unmatched','explicit_nonship','duplicate'))
                assert met['tp']+met['fn']==scope['ships']
    put('verification.json',dict(all_four_fits_have_identical_frozen_candidate_coordinates=True,
         total_candidate_rows_checked_over_four_fits_and_scopes=lines,maximum_score_difference=max_delta,
         conditional_rank_sum_and_grouped_precision_reproduced=True,locked_threshold_file_identical_at_both_late_dates=True,
         posthoc_identity_on_frozen_baseline_candidates=candidate,
         diagnostic_scope='Candidate labels assigned once by unmodified ordinary detector rank. TP vs explicit nonship only. Multiple candidates may be close to one nonship; unmatched and uncertain alarms excluded.'))
    q.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);main(p.parse_args().data)
