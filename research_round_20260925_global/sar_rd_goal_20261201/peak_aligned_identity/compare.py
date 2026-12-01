"""Compare fitting at the author centre versus a genuine preselected peak on identical July events."""
from collections import Counter,defaultdict
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'all_reference_identity'))
import run as prior
from run import EARLY,LATER,OLD,audit,get,evaluate_heads
sys.path.insert(0,str(HERE.parent/'identity_center_peak'))
from audit_positions import link as late_link

ARMS=('center_power','peak_power','center_feature','peak_feature')


def dump(file,obj):
    (HERE/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def training_rows(day,data):
    """The whole nominal reference set vetoes ambiguous peaks; only confirmed training cells are permitted."""
    checks=get(HERE/'blind.json')
    assert set(checks)==set(EARLY) and all(v['reference_rows_used_to_build_peaks']==0 for v in checks.values())
    coords,_,_=audit.geometry(day,data)
    eligible=[v for v in coords if v['valid_loss'] and v['role'] in ('ship','nonship')]
    with np.load(data/prior.HERE.name/(day+'_features.npz')) as f:
        center=f['refs']
        assert np.array_equal(f['role'],[v['role']=='ship' for v in eligible])
    index={id(o):i for i,o in enumerate(eligible)}
    with np.load(data/HERE.name/(day+'_blind.npz')) as v:
        calls=v['calls']
        peak=v['features']
    aff_type=audit.scan.geolibs()[0];s=audit.scan.geometry(day)
    aff,inv=s[5]*aff_type.scale(2),s[-1]
    lon,lat=np.deg2rad(inv.transform(*(aff*(calls[:,2]+.5,calls[:,1]+.5))))
    point=6371008.8*np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=1)
    truth=np.stack([p['xyz'] for p in coords])
    neighborhoods=cKDTree(truth).query_ball_point(point,200.)
    used=set();chosen={};ever=set();ever_exclusive=set();roles=Counter();selected_role=Counter()
    for ci,near in enumerate(neighborhoods):
        by_dist=sorted(near,key=lambda j:(np.linalg.norm(point[ci]-truth[j]),j))
        ever.update(near)
        if len(near)==1:ever_exclusive.add(near[0])
        boats=[j for j in by_dist if coords[j]['role']=='ship']
        hit=next((j for j in boats if j not in used),None)
        if hit is not None:
            role='tp';used.add(hit)
        elif boats:role='duplicate'
        elif any(coords[j]['role']=='uncertain' for j in near):role='ignored'
        else:role='explicit_nonship' if near else 'unmatched'
        roles[role]+=1
        if role not in ('tp','explicit_nonship') or len(near)!=1:continue
        j=near[0]
        if id(coords[j]) not in index or j in chosen:continue
        chosen[j]=ci;selected_role[role]+=1
    rr=np.array([index[id(coords[j])] for j in chosen],int);pp=np.array(list(chosen.values()),int)
    assert len(set(rr))==len(set(pp))==len(rr) and len(rr)>0
    labels=np.array([coords[j]['role']=='ship' for j in chosen])
    off=point[pp]-truth[list(chosen)]
    distance=np.linalg.norm(off,axis=1)
    same_cell=np.array([calls[i,1]==coords[j]['row'] and calls[i,2]==coords[j]['col'] for j,i in chosen.items()])
    same_err=float(np.max(np.abs(center[rr[same_cell]]-peak[pp[same_cell]]))) if same_cell.any() else None
    assert same_err is None or same_err<2e-5
    info={}
    for role in ('ship','nonship'):
        group={j for j,p in enumerate(coords) if id(p) in index and p['role']==role}
        final=group&chosen.keys();d=distance[labels==(role=='ship')]
        info[role]=dict(eligible=len(group),retained=len(final),no_peak_within_200m=len(group-ever),
            only_ambiguous_peaks=len((group&ever)-ever_exclusive),
            exclusive_exists_but_rejected_by_original_assignment=len((group&ever_exclusive)-chosen.keys()),
            median_p90_match_distance_m=[float(np.median(d)),float(np.percentile(d,90))] if len(d) else None)
        assert sum(info[role][k] for k in ('retained','no_peak_within_200m','only_ambiguous_peaks','exclusive_exists_but_rejected_by_original_assignment'))==len(group)
    expected=np.where(labels,'ship','nonship')
    assert Counter(expected)==Counter({k:m['retained'] for k,m in info.items()})
    summary=dict(admission=info,nominal_events_for_ambiguity=len(coords),pool_roles=roles,
                 distinct_training_candidates=len(calls),same_20m_cell=int(same_cell.sum()),same_cell_feature_max_error=same_err)
    print(day,info,flush=True)
    return center[rr],peak[pp],labels,summary


def scores(value,state):
    z=(value.astype('f8')-state['mean'])/state['sd']
    return {k:(z[:,24:] if k.endswith('power') else z[:,:24])@state[k+'_coef']+state[k+'_b'][0] for k in ARMS}


def fit(data):
    center=[];peak=[];labels=[];dates=[];admission={}
    for day in EARLY:
        x,p,y,meta=training_rows(day,data)
        center.append(x);peak.append(p);labels.append(y);dates.extend([day]*len(y));admission[day]=meta
    y=np.concatenate(labels).astype(int);dates=np.array(dates)
    weight=np.zeros(len(y));strata={}
    for d in EARLY:
        strata[d]={}
        for ident,role in [(1,'ship'),(0,'nonship')]:
            select=(dates==d)&(y==ident)
            if not select.any():raise ValueError('No eligible event in day/class stratum')
            weight[select]=317./(4*select.sum());strata[d][role]=int(select.sum())
    with np.load(data/prior.HERE.name/'linear.npz') as q:params={k:q[k] for k in ('mean','sd')}
    summaries={}
    for arm in ARMS:
        source=np.vstack(center if arm.startswith('center') else peak)
        z=(source-params['mean'])/params['sd']
        z=z[:,24:] if arm.endswith('power') else z[:,:24]
        clf=LogisticRegression(C=1,penalty='l2',solver='lbfgs',max_iter=1000,tol=1e-8)
        clf.fit(z,y,sample_weight=weight)
        assert max(clf.n_iter_)<1000 and np.isclose(weight.sum(),317)
        params[arm+'_coef']=clf.coef_[0];params[arm+'_b']=clf.intercept_
        summaries[arm]=dict(steps=int(clf.n_iter_[0]),features=z.shape[1],events=len(y))
    np.savez(data/HERE.name/'linear.npz',**params)
    dump('training.json',dict(by_day=admission,shared_fit_strata=strata,models=summaries,
                              earlier_training_peaks_in_sample=True,weight_total=317,standardization_from_original_july_centres=True))


def apply(day,data):
    cache=data/HERE.name
    with np.load(data/prior.HERE.name/(day+'_features.npz')) as f,np.load(cache/'linear.npz') as q:
        for scope in (('full',) if day in EARLY else ('full','sub')):
            suffix='' if scope=='full' else '_sub'
            with np.load(data/OLD.name/(day+suffix+'_calls.npz')) as v:base=v['ordinary']
            model={'ordinary':base}
            for k,s in scores(f[scope+'_features'],q).items():
                fused=log_expit(base[:,0])+log_expit(s)
                order=np.argsort(-fused,kind='stable')
                model[k]=np.column_stack((fused[order],base[order,1:]))
                assert np.array_equal(model[k][np.argsort(order),1:],base[:,1:])
            np.savez_compressed(cache/(day+suffix+'_calls.npz'),**model)
    src=get(prior.HERE/f'scan_{day}.json')
    dump(f'scan_{day}.json',dict(area_km2=src['area_km2'],cells=src['cells'],isolated_cells=src['isolated_cells'],
        isolated_area_km2=src['isolated_area_km2'],fixed_candidate_counts=src['fixed_candidates'],identical_sites_to_ordinary=True))


def paired_later(data):
    res=defaultdict(list)
    old=get(HERE.parent/'fixed_candidates_identity/results.json')['pooled']
    old_pair=get(HERE.parent/'identity_center_peak/results.json')
    with np.load(data/HERE.name/'linear.npz') as state:
        for day in LATER:
            all_rows=[p for p in audit.geometry(day,data) if p['region']!='outside_support']
            refs=[p for p in all_rows if p['role'] in ('ship','nonship')]
            lookup={id(p):i for i,p in enumerate(refs)}
            with np.load(data/prior.HERE.name/(day+'_features.npz')) as f:
                assert np.array_equal(f['role'],[p['role']=='ship' for p in refs])
                for scope,feature,suff in [('full_supported','full',''),('external_supported','sub','_sub')]:
                    bank=np.load(data/OLD.name/(day+suff+'_calls.npz'))['ordinary']
                    cutoff=old[scope]['models']['baseline']['ranking']['first_group_at_recall80']['threshold']
                    use=np.flatnonzero(bank[:,0]>=cutoff)
                    known=[p for p in all_rows if scope=='full_supported' or p['region']=='isolated']
                    _,_,chosen=late_link(bank[use],known,day)
                    ids=[lookup[id(known[j])] for j in chosen]
                    peaks=use[[i for i,dist in chosen.values()]]
                    y=f['role'][ids]
                    prev=old_pair[day][scope]['paired']['all']['at_detector_peak']
                    assert int(y.sum())==prev['ships'] and int((~y).sum())==prev['nonships']
                    for pos,vals in [('peak',f[feature+'_features'][peaks]),('center',f['refs'][ids])]:
                        for arm,s in scores(vals,state).items():
                            for d in (day,'pooled'):res[d,scope,pos,arm].append((y,s))
    result={}
    for (day,scope,pos,k),lst in res.items():
        y,s=[np.concatenate(v) for v in zip(*lst)]
        result.setdefault(day,{}).setdefault(scope,{}).setdefault(pos,{})[k]=dict(ships=int(y.sum()),nonships=int((~y).sum()),
            auroc=float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None,
            ap=float(average_precision_score(y,s)) if len(np.unique(y))==2 else None)
    dump('paired_later.json',result)


def main(stage,data):
    evaluate_heads.HERE=HERE
    if stage=='july':
        fit(data)
        for day in EARLY:apply(day,data)
        evaluate_heads.calibrate(data)
    else:
        assert get(HERE/'thresholds.json')['ships']==88
        lock=hashlib.sha256((HERE/'thresholds.json').read_bytes()).digest()
        for day in LATER:apply(day,data)
        evaluate_heads.evaluate(data)
        paired_later(data)
        assert hashlib.sha256((HERE/'thresholds.json').read_bytes()).digest()==lock


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['july','later']);p.add_argument('data',type=Path)
    a=p.parse_args();main(a.stage,a.data)
