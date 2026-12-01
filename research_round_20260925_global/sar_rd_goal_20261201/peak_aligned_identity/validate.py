"""Validate exclusive July pairs and fixed-candidate reranking via independent matrix calculations."""
from collections import Counter
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from compare import HERE,OLD,EARLY,LATER,ARMS,prior,audit,get,dump
from evaluate import xyz


def main(data):
    cache=data/HERE.name
    # Coordinates only pass between local functions and are never exported.
    from score_ground import mark_scene
    train=get(HERE/'training.json');checked={}
    samples={s:[] for s in ('center','peak','y','date')}
    for day in EARLY:
        refs,_,_=audit.geometry(day,data)
        events=[(r['role'],r['xyz']) for r in refs]
        retained=[i for i,r in enumerate(refs) if r['valid_loss'] and r['role'] in ('ship','nonship')]
        order={i:j for j,i in enumerate(retained)}
        geo=audit.scan.geometry(day)
        affine=geo[5]*audit.scan.geolibs()[0].scale(2)
        with np.load(cache/(day+'_blind.npz')) as f:
            rows=f['calls']
            alarms=xyz(rows,geo[-1],affine)
            mark,merged=mark_scene(events,alarms)
            assert not merged and Counter(t for _,t in mark)==train['by_day'][day]['pool_roles']
            mat=cdist([p for _,p,_ in alarms],[p for _,p in events])
            near=mat<=200
            unique=np.flatnonzero(near.sum(1)==1)
            index={}
            for ci in unique:
                ri=np.flatnonzero(near[ci])[0]
                if ri in order and mark[ci][1] in ('tp','explicit_nonship'):
                    index.setdefault(ri,ci)
            rr=list(index);cc=list(index.values())
            counts=Counter(refs[j]['role'] for j in rr)
            assert counts==train['shared_fit_strata'][day]
            with np.load(data/prior.HERE.name/(day+'_features.npz')) as old:
                samples['center'].extend(old['refs'][[order[j] for j in rr]])
            samples['peak'].extend(f['features'][cc])
            samples['y'].extend([refs[j]['role']=='ship' for j in rr])
            samples['date'].extend([day]*len(rr))
            checked[day]=dict(retained_roles=dict(counts),candidate_count=len(alarms))
    y=np.asarray(samples['y'],float);d=np.array(samples['date'])
    w=np.array([317/(4*((y==a)&(d==b)).sum()) for a,b in zip(y,d)])
    effective=float(w.sum()**2/(w@w))
    residuals={}
    with np.load(cache/'linear.npz') as model:
        for arm in ARMS:
            x=np.asarray(samples[arm.split('_')[0]],float)
            dim=slice(24,26) if arm.endswith('power') else slice(24)
            x=((x-model['mean'])/model['sd'])[:,dim]
            beta=model[arm+'_coef'];a=model[arm+'_b'][0]
            err=w*(expit(x@beta+a)-y)
            # For L2/C=1 the summed weighted loss has stationarity X^T e + beta = 0.
            residuals[arm]=float(max(abs(err.sum()),np.max(np.abs(x.T@err+beta))))
            assert residuals[arm]<.05,(arm,residuals[arm])
        max_diff=0.;pairs=0
        for day in (*EARLY,*LATER):
            for suffix,scope in ([('','full')] if day in EARLY else [('','full'),('_sub','sub')]):
                with np.load(data/OLD.name/(day+suffix+'_calls.npz')) as old:base=old['ordinary']
                with np.load(data/prior.HERE.name/(day+'_features.npz')) as f:
                    v=(f[scope+'_features']-model['mean'])/model['sd']
                with np.load(cache/(day+suffix+'_calls.npz')) as m:
                    for arm in ARMS:
                        pred=m[arm];ix=np.lexsort((pred[:,2],pred[:,1]));jx=np.lexsort((base[:,2],base[:,1]))
                        assert np.array_equal(pred[ix,1:],base[jx,1:])
                        x=v[:,24:] if arm.endswith('power') else v[:,:24]
                        val=x@model[arm+'_coef']+model[arm+'_b'][0]
                        score=-np.logaddexp(0,-val)-np.logaddexp(0,-base[:,0])
                        delta=float(abs(score[jx]-pred[ix,0]).max())
                        max_diff=max(max_diff,delta);pairs+=len(ix)
        assert max_diff<1e-12
    result=get(HERE/'pooled.json')
    all_prior=get(prior.HERE/'pooled.json')
    for scope,v in result.items():
        assert v['models']['ordinary']==all_prior[scope]['models']['ordinary']
        assert not any(m['ranking']['any_joint_p90_r80_d1'] for m in v['models'].values())
    dump('verification.json',dict(independent_200m_match_and_matrix_pair_counts=checked,
        weighted_kish_effective_n=effective,logistic_total_loss_first_order_max_absolute_residual=residuals,
        candidate_rows_all_methods_all_domains=pairs,max_independent_score_difference=max_diff,all_ordinary_scores_identical=True,
        no_joint_p90_r80_d1_in_any_registered_scope=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);main(p.parse_args().data)
