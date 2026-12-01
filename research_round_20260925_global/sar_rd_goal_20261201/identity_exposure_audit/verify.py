"""Compare independent event lists to both newly fitted identity heads and their label control."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from audit import HERE,EARLY,SEEDS,WIN,geometry,ROLES,schedule,get


def spatial_groups(events,radius=200):
    if not events:
        return dict(events=0,components=0,multi_event_components=0,largest=0)
    xyz=np.stack([p['xyz'] for p in events])
    cutoff=2*6371008.8*np.sin(radius/(2*6371008.8))
    comps,labels=connected_components(csr_matrix(cdist(xyz,xyz)<=cutoff),directed=False)
    hist=np.bincount(labels)
    return dict(events=len(events),components=comps,multi_event_components=int((hist>1).sum()),largest=int(hist.max()))


def main(data):
    original=get(HERE/'results.json')
    logs=get(HERE.parent/'dense_identity_heads'/'training.json')
    events=[];centers=[];saved_fields=[];window_sets=defaultdict(list)
    for day in EARLY:
        points,n,meta=geometry(day,data)
        with np.load(data/'dense_identity_heads'/(day+'_targets.npz')) as inp:
            ids=inp['identity']
            expected=np.full_like(ids,-1)
            for p in points:
                if not p['valid_loss'] or p['role']=='uncertain':
                    continue
                ix=(p['window'],p['row']%WIN,p['col']%WIN)
                assert expected[ix]<0
                expected[ix]=int(p['role']=='ship')
            assert np.array_equal(expected,ids)
            assert np.array_equal(inp['heat']==1,ids>=0)
        saved_fields.append(ids)
        events.append(points)
        centers.append(n)
    per_seed={}
    combined_ids=np.concatenate(saved_fields)
    offsets=np.cumsum([0]+[len(x) for x in centers])
    for seed in SEEDS:
        order,sig=schedule(centers,seed)
        freq=np.bincount(order.ravel(),minlength=len(combined_ids))
        exposed=defaultdict(list)
        for i,day in enumerate(EARLY):
            window_sets[day].append(set(np.flatnonzero(freq[offsets[i]:offsets[i+1]])))
            for p in events[i]:
                if p['window'] is not None:
                    p['draws'][seed]=int(freq[offsets[i]+p['window']])
                if p['valid_loss'] and p['role'] in ROLES[:2]:
                    exposed[i,p['draws'][seed]].append((p['window'],p['row']%WIN,p['col']%WIN,p['role']))
        rng=np.random.default_rng(np.random.SeedSequence([seed,14861]))
        changes=Counter()
        by_role=Counter()
        pure=Counter()
        for (d,n),members in sorted(exposed.items()):
            labels=np.array([v[-1]=='ship' for v in sorted(members)],dtype='i1')
            permuted=rng.permutation(labels)
            changed=int((labels!=permuted).sum())
            changes['changed_presentations']+=n*changed
            if not n:continue
            changes['changed_presented_events']+=changed
            if len(np.unique(labels))==1:pure[d]+=len(labels)
            by_role['ship']+=int(labels.sum())*n
            by_role['nonship']+=int((labels==0).sum())*n
        true=logs['fits'][f'true_{seed}']
        assert true['schedule_sha256']==sig
        assert true['label_ship_exposure']==by_role['ship'] and true['label_nonship_exposure']==by_role['nonship']
        info=logs['identity_permutations'][str(seed)]
        assert info['whole']['changed_exposures']==changes['changed_presentations']
        assert sum(v['presented_changed_distinct_centers'] for v in info['by_date'].values())==changes['changed_presented_events']
        per_seed[seed]=dict(**changes,labels_by_role=dict(by_role),events_in_single_class_presented_shuffle_strata=dict(zip(EARLY,[pure[0],pure[1]])))
    by_day={}
    for i,day in enumerate(EARLY):
        pop=events[i]
        a,b=window_sets[day]
        by_day[day]=dict(union_distinct_windows=len(a|b),intersection_distinct_windows=len(a&b),groups={})
        for k in ROLES[:2]:
            usable=[p for p in pop if p['role']==k and p['valid_loss']]
            seen=[p for p in usable if any(p['draws'].values())]
            assert len(seen)==original['by_early_date'][day]['exposures'][k]['either_seed']['events']
            by_day[day]['groups'][k]=dict(all_train=spatial_groups(usable),either_seed=spatial_groups(seen),
                per_seed_200m={seed:spatial_groups([p for p in seen if p['draws'][seed]]) for seed in SEEDS},
                posthoc_smaller_radii_either_seed={radius:spatial_groups(seen,radius) for radius in (50,100)})
    for early_population,dates in original['later_within_200m'].items():
        for day,regions in dates.items():
            for ref,roles in regions['isolated'].items():
                for cat,counts in roles.items():assert counts['late_with_neighbor']==0
            for role,types in regions['all_supported'].items():
                for t,c in types.items():
                    assert c['one_to_one_max']<=min(c['early_with_neighbor'],c['late_with_neighbor'])
    out=dict(independent_target_arrays_identical=True,independent_model_exposures_identical=True,
        independently_verified_pairwise_false_labels=True,geographic_isolation_no_200m_overlap=True,
        per_seed=per_seed,by_day=by_day)
    (HERE/'verification.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    main(parser.parse_args().data)
