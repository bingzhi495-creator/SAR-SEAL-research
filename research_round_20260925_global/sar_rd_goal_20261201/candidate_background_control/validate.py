"""Recheck July weak sample selection and loss stationarity from the original candidate matrix."""
import argparse,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from fit_and_score import HERE,OLD,EARLY,LATER,ARMS,get,put,registered,prior,audit,xyz,source_points


def main(data):
    from score_ground import mark_scene
    parts={k:[] for k in ('anchor','y','high','random')}
    metadata=get(HERE/'training.json');daychecks={}
    for day in EARLY:
        refs,_,_=audit.geometry(day,data)
        events=[(r['role'],r['xyz']) for r in refs]
        geo=audit.scan.geometry(day);aff=geo[5]*audit.scan.geolibs()[0].scale(2)
        with np.load(data/registered.HERE.name/(day+'_blind.npz')) as src:
            calls=src['calls'];features=src['features'][:,:24]
        alarms=xyz(calls,geo[-1],aff);points=np.stack([p for _,p,_ in alarms])
        marks,merged=mark_scene(events,alarms)
        assert not merged
        distance=cdist(points,np.stack([p for _,p in events]))
        only=distance<=200
        anchored={}
        for i in np.flatnonzero(only.sum(1)==1):
            j=np.flatnonzero(only[i])[0]
            if refs[j]['valid_loss'] and marks[i][1] in ('tp','explicit_nonship'):anchored.setdefault(j,i)
        j=list(anchored);ix=np.array(list(anchored.values()))
        y=np.array([refs[t]['role']=='ship' for t in j])
        parts['anchor'].append(features[ix]);parts['y'].append(y)
        cell=calls[:,1:].astype(int)//512
        blocks=Counter(map(tuple,cell[ix]))
        everyone=source_points(day)
        nearest=np.concatenate([cdist(a,everyone).min(1) for a in np.array_split(points,16)])
        elig=(nearest>600)&(np.array([k for _,k in marks])=='unmatched')
        groups={k:[] for k in ('high','random')}
        for (r,c),num in sorted(blocks.items()):
            matches=np.flatnonzero(elig&(cell[:,0]==r)&(cell[:,1]==c))
            high=sorted(matches,key=lambda v:-calls[v,0])[:num]
            rng=np.random.default_rng(np.random.SeedSequence([20261203,771,int(day),int(r*512),int(c*512)]))
            random=rng.choice(matches,min(num,len(matches)),replace=False)
            groups['high'].extend(high);groups['random'].extend(random)
        report=metadata['by_day'][day]
        assert len(blocks)==report['anchor_blocks']
        for arm,pick in groups.items():
            assert len(pick)==len(set(pick))==report['selected'][arm]['weak_backgrounds']
            assert abs(float(nearest[pick].min())-report['selected'][arm]['minimum_distance_to_any_product_reference_m'])<1e-8
            assert np.allclose(np.quantile(calls[pick,0],[.25,.5,.75]),report['selected'][arm]['original_logit_q25_median_q75'])
            parts[arm].append(features[pick])
        nshared=len(set(groups['high'])&set(groups['random']))
        assert nshared==report['shared_weak_between_arms']
        daychecks[day]=dict(checked_anchors=len(ix),checked_per_weak_arm=len(groups['high']),checked_blocks=len(blocks),overlap=nshared)
    x=np.vstack(parts['anchor']);y=np.concatenate(parts['y'])
    w=np.where(y,158.5/y.sum(),158.5/(~y).sum())
    loss={};max_diff=0.;rows=0
    with np.load(data/HERE.name/'linear.npz') as mod:
        for arm in ARMS:
            xx=x;yy=y;ww=w
            if arm!='anchors':
                added=np.vstack(parts[arm]);xx=np.vstack((x,added));yy=np.r_[y,np.zeros(len(added),bool)];ww=np.r_[w,np.full(len(added),79.25/len(added))]
            z=(xx.astype('f8')-mod['mean'])/mod['sd'];coef=mod[arm+'_coef']
            err=ww*(expit(z@coef+mod[arm+'_b'][0])-yy)
            loss[arm]=float(max(abs(err.sum()),abs(z.T@err+coef).max()))
            assert loss[arm]<.01
        for day in (*EARLY,*LATER):
            for tag,suffix in ([('full','')] if day in EARLY else [('full',''),('sub','_sub')]):
                with np.load(data/OLD.name/(day+suffix+'_calls.npz')) as old:base=old['ordinary']
                with np.load(data/prior.HERE.name/(day+'_features.npz')) as feat:
                    x=(feat[tag+'_features'][:,:24]-mod['mean'])/mod['sd']
                with np.load(data/HERE.name/(day+suffix+'_calls.npz')) as actual:
                    assert np.array_equal(actual['ordinary'],base)
                    a=np.lexsort((base[:,2],base[:,1]))
                    for k in ARMS:
                        now=actual[k];b=np.lexsort((now[:,2],now[:,1]))
                        assert np.array_equal(base[a,1:],now[b,1:])
                        expected=-np.logaddexp(0,-base[:,0])-np.logaddexp(0,-x@mod[k+'_coef']-mod[k+'_b'][0])
                        max_diff=max(max_diff,float(np.max(abs(now[b,0]-expected[a]))));rows+=len(now)
    assert max_diff<1e-11
    checks=get(HERE/'pooled.json');baseline=get(prior.HERE/'pooled.json')
    lock=hashlib.sha256((HERE/'thresholds.json').read_bytes()).hexdigest()
    assert all(get(HERE/f'scores_{d}.json')['july_locks_sha256']==lock for d in LATER)
    for k,scope in checks.items():
        assert scope['models']['ordinary']==baseline[k]['models']['ordinary']
        for arm,m in scope['models'].items():
            assert not m['ranking']['any_joint_p90_r80_d1']
            for a in list(m['locked'].values())+[m['ranking']['first_group_at_recall80']]:
                if a is not None:
                    assert a['fp']==sum(a['breakdown'].get(t,0) for t in ('unmatched','explicit_nonship','duplicate'))
                    assert a['tp']+a['fn']==scope['ships']
    put('verification.json',dict(july_matrix_resampling=daychecks,weighted_logistic_gradient_max_abs=loss,
        candidate_rows_all_methods_and_domains=rows,maximum_score_difference=max_diff,
        all_original_baseline_scores_exact=True,both_late_dates_used_same_july_thresholds=True,no_joint_engineering_pass=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);main(p.parse_args().data)
