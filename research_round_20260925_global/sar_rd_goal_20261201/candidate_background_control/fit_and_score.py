"""Fit weak-background controls on exact July training-region candidates and replay fixed later pools."""
import argparse,csv,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import log_expit
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'peak_aligned_identity'))
import compare as registered
from compare import EARLY,LATER,OLD,get,prior,audit,evaluate_heads
from evaluate import xyz

ARMS=('anchors','high','random')


def put(file,obj):
    (HERE/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def source_points(day):
    """Full mother product, including observations outside the registered search sea."""
    geo=audit.scan.geometry(day)
    places=set()
    with (geo[1]/'source.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['SLC_product_identifier']==geo[4]['product']:
                places.add((float(row['detect_lon']),float(row['detect_lat'])))
    lon,lat=np.deg2rad(sorted(places)).T
    return 6371008.8*np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=1)


def samples(day,data):
    from score_ground import mark_scene
    pop,_,_=audit.geometry(day,data)
    events=[(r['role'],r['xyz']) for r in pop]
    geo=audit.scan.geometry(day)
    aff=geo[5]*audit.scan.geolibs()[0].scale(2)
    with np.load(data/registered.HERE.name/(day+'_blind.npz')) as z:
        bank=z['calls'];features=z['features'][:,:24].astype('f8')
    alarms=xyz(bank,geo[-1],aff)
    points=np.stack([v[1] for v in alarms])
    marks,merged=mark_scene(events,alarms)
    assert not merged and np.array_equal(bank[:,0],[s for s,_ in marks])
    kinds=np.array([t for _,t in marks])
    assert Counter(kinds)==get(registered.HERE/'training.json')['by_day'][day]['pool_roles']
    near=cKDTree(np.stack([r['xyz'] for r in pop])).query_ball_point(points,200.)
    use={}
    for i,(adj,k) in enumerate(zip(near,kinds)):
        if len(adj)!=1 or k not in ('tp','explicit_nonship'):continue
        j=adj[0]
        if pop[j]['valid_loss'] and pop[j]['role'] in ('ship','nonship'):use.setdefault(j,i)
    anchor=np.array(list(use.values()))
    labels=np.array([pop[j]['role']=='ship' for j in use])
    counts=Counter('ship' if y else 'nonship' for y in labels)
    assert counts==get(registered.HERE/'training.json')['shared_fit_strata'][day]
    # Independently compare against the complete previous prototype feature and event ordering.
    _,previous,expected,_=registered.training_rows(day,data)
    assert np.array_equal(previous[:,:24],features[anchor]) and np.array_equal(expected,labels)
    all_refs=source_points(day)
    nearest=cKDTree(all_refs).query(points,k=1)[0]
    possible=(nearest>600.)&(kinds=='unmatched')
    block=(bank[:,1:].astype(int)//512)*512
    quota=Counter(map(tuple,block[anchor]))
    picked={'high':[],'random':[]}
    eligible_total=shortfall=short_blocks=0
    for (r,c),n in sorted(quota.items()):
        valid=np.flatnonzero((block[:,0]==r)&(block[:,1]==c)&possible)
        num=min(len(valid),n)
        eligible_total+=len(valid);shortfall+=n-num;short_blocks+=int(num<n)
        assert np.all(bank[valid[:-1],0]>=bank[valid[1:],0])
        picked['high'].extend(valid[:num])
        rng=np.random.default_rng(np.random.SeedSequence([20261203,771,int(day),int(r),int(c)]))
        picked['random'].extend(rng.choice(valid,num,replace=False))
    picked={k:np.array(v,int) for k,v in picked.items()}
    diagnostics={}
    for k,v in picked.items():
        assert len(np.unique(v))==len(v) and possible[v].all() and not np.intersect1d(anchor,v).size
        diagnostics[k]=dict(weak_backgrounds=len(v),minimum_distance_to_any_product_reference_m=float(nearest[v].min()) if len(v) else None,
            median_distance_to_any_product_reference_m=float(np.median(nearest[v])) if len(v) else None,
            original_logit_q25_median_q75=np.quantile(bank[v,0],[.25,.5,.75]).tolist() if len(v) else None)
    assert Counter(map(tuple,block[picked['high']]))==Counter(map(tuple,block[picked['random']]))
    report=dict(anchors=counts,anchor_blocks=len(quota),entire_mother_product_unique_reference_coordinates=len(all_refs),
        eligible_weak_in_anchor_blocks=int(eligible_total),quota_shortfall=int(shortfall),short_blocks=int(short_blocks),
        selected=diagnostics,shared_weak_between_arms=len(np.intersect1d(picked['high'],picked['random'])))
    return features[anchor],labels,{k:features[v] for k,v in picked.items()},report


def fit(data):
    ax=[];ay=[];background=defaultdict(list);summary={}
    for day in EARLY:
        x,y,by,m=samples(day,data)
        ax.append(x);ay.append(y);summary[day]=m
        for k,v in by.items():background[k].append(v)
    anchor=np.vstack(ax);y=np.concatenate(ay)
    assert y.sum()==122 and (~y).sum()==68
    with np.load(data/prior.HERE.name/'linear.npz') as f:
        params=dict(mean=f['mean'][:24],sd=f['sd'][:24])
    weights=np.where(y,158.5/y.sum(),158.5/(~y).sum())
    result={}
    for arm in ARMS:
        a=anchor;target=y;w=weights
        if arm!='anchors':
            b=np.vstack(background[arm]);n=len(b);assert n>0
            a=np.vstack([anchor,b])
            target=np.r_[y,np.zeros(n,bool)]
            w=np.r_[weights,np.full(n,79.25/n)]
        z=(a-params['mean'])/params['sd']
        clf=LogisticRegression(C=1,penalty='l2',solver='lbfgs',max_iter=1000,tol=1e-8)
        clf.fit(z,target,sample_weight=w)
        assert max(clf.n_iter_)<1000
        params[arm+'_b']=clf.intercept_;params[arm+'_coef']=clf.coef_[0]
        result[arm]=dict(anchors=len(anchor),weak_backgrounds=len(a)-len(anchor),labels_in_loss=len(a),
            true_ship_weight=158.5,confirmed_nonship_weight=158.5,weak_negative_weight=float(w[len(anchor):].sum()),
            intercept_unpenalized=True,iterations=int(clf.n_iter_[0]))
    np.savez(data/HERE.name/'linear.npz',**params)
    put('training.json',dict(by_day=summary,fits=result,features=24,frozen_candidate_generator=True,
        classifier_train_groups=EARLY,all_anchor_features_and_labels_match_previous=True))


def apply(day,data):
    cache=data/HERE.name
    with np.load(data/prior.HERE.name/(day+'_features.npz')) as f,np.load(cache/'linear.npz') as q:
        for scope in (('full',) if day in EARLY else ('full','sub')):
            suffix='' if scope=='full' else '_sub'
            with np.load(data/OLD.name/(day+suffix+'_calls.npz')) as z:base=z['ordinary']
            v=(f[scope+'_features'][:,:24].astype('f8')-q['mean'])/q['sd']
            scores={'ordinary':base}
            for arm in ARMS:
                identity=v@q[arm+'_coef']+q[arm+'_b'][0]
                value=log_expit(base[:,0])+log_expit(identity)
                ix=np.argsort(-value,kind='stable')
                scores[arm]=np.column_stack((value[ix],base[ix,1:]))
                assert np.array_equal(scores[arm][np.argsort(ix),1:],base[:,1:])
            np.savez_compressed(cache/(day+suffix+'_calls.npz'),**scores)
    src=get(prior.HERE/f'scan_{day}.json')
    put(f'scan_{day}.json',dict(area_km2=src['area_km2'],cells=src['cells'],isolated_cells=src['isolated_cells'],
        isolated_area_km2=src['isolated_area_km2'],fixed_candidates=src['fixed_candidates'],identical_candidate_sets=True))


def main(stage,data):
    (data/HERE.name).mkdir(exist_ok=True,parents=True)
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
        assert hashlib.sha256((HERE/'thresholds.json').read_bytes()).digest()==lock


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('july','later'));p.add_argument('data',type=Path)
    a=p.parse_args();main(a.stage,a.data)
