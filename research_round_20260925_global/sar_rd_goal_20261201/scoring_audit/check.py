"""Independently check common denominators and maximum-cardinality ship associations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from shapely.geometry import shape
from shapely.prepared import prep

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_ground import geocode,reference_by_product


def read(p):return json.loads(p.read_text(encoding='utf8'))


def verify_table(root):
    work=read(root/'workpoints_val.json');base=read(root/'polarimetric_rerank/ground_physics_history_ne.json')
    if len({r['file'] for r in work['rows']})!=len(work['rows']):raise ValueError('Duplicate source files')
    ref={p:(v['truth'],v['area_km2']) for p,v in base['acquisitions'].items()}
    counts=Counter()
    for r in work['rows']:
        j=read(root/r['file'])
        assert j['reference_roles']=={'ship':87,'nonship':149,'uncertain':33}
        assert j['exposure']=='val_searchable_water.geojson' and j['split']=='validation'
        assert (j['association_m'],j['cross_patch_dedup_m'])==(200,75)
        assert ref=={p:(v['truth'],v['area_km2']) for p,v in j['acquisitions'].items()}
        assert abs(j['area_km2']-sum(a for _,a in ref.values()))<1e-7
        assert j['independent_test_status']=='unscored' and j['operational_false_alert_density'] is None
        assert r['model']==j['model'] and r['all_three']==j['benchmark_pass']
        for key,agg in [('first80','at_recall80'),('best_budget','at_precision90_and_area_budget')]:
            point,compact=j[key],r[agg]
            if point is None:assert compact is None;continue
            assert all(point[k]==v for k,v in compact.items())
            t,f=point['tp'],point['fp'];assert point['fn']==87-t
            assert abs(point['recall']-t/87)<1e-10 and abs(point['precision']-t/(t+f))<1e-10
            assert abs(point['fp_per_1000_km2']-1000*f/j['area_km2'])<1e-9
            assert point['breakdown'].get('tp',0)==t
            assert sum(point['breakdown'].get(k,0) for k in ('duplicate','explicit_nonship','unmatched'))==f
            assert all(v[key]['threshold']==point['threshold'] for v in j['acquisitions'].values())
            assert sum(v[key]['tp'] for v in j['acquisitions'].values())==t
            assert sum(v[key]['fp'] for v in j['acquisitions'].values())==f
            counts[key]+=1
        assert not j['benchmark_pass']
        counts[j['input']]+=1
    return dict(number_of_table_rows=len(work['rows']),unique_source_files=len(set(r['file'] for r in work['rows'])),
                acquisitions=ref,reference_roles=base['reference_roles'],area_km2=base['area_km2'],
                checked_point_and_input_counts=dict(counts),passed_joint=0)


def retain(calls,threshold):
    candidates=sorted((r for r in calls if r[0]>=threshold),key=lambda r:-r[0]);kept=[]
    for score,pos,patch in candidates:
        if not any(p!=patch and np.linalg.norm(pos-pt)<=75 for pt,p in kept):kept.append((pos,patch))
    return np.array([pos for pos,_ in kept]).reshape(-1,3),len(candidates)-len(kept)


def cardinality(edges):
    if not edges.any():return 0
    result=maximum_bipartite_matching(csr_matrix(edges),perm_type='column')
    return int((result>=0).sum())


def split_scope(root):
    base=root/'intake_local/full_labels'
    tr=read(base/'train/patch_to_acquisition.json')['id_to_sar_product']
    va=read(base/'val/patch_to_acquisition.json')['id_to_sar_product']
    tp,vp=set(tr.values()),set(va.values())
    # A product ID distinguishes tiles; mission and absolute orbit distinguish overpasses.
    def orbit(p):return p[:3]+'/'+p.split('_')[-3]
    to,vo={orbit(p) for p in tp},{orbit(p) for p in vp}
    assert (len(tr),len(va),len(tp),len(vp))==(2671,311,10,2)
    assert not(set(tr)&set(va) or tp&vp or to&vo)
    calibration=read(root/'phase_train_calibration.json')['training_chart_ids']
    assert all(str(i) in tr for i in calibration)
    fut=read(root/'historical_context/admission.json')['validation_filter_counts']
    for p in vp:
        prior=fut[p]['prior_products'];assert set(prior)<=tp
        assert all(s.split('_')[-4]<p.split('_')[-5] for s in prior)
    return dict(train_charts=len(tr),validation_charts=len(va),unique_training_products=len(tp),unique_validation_products=len(vp),
                shared_chart_ids=0,shared_products=0,shared_mission_absolute_orbits=0,phase_calibration_train_chart_count=len(calibration),
                history_prior_training_product_counts=[len(fut[p]['prior_products']) for p in sorted(vp)])


def compare(events,calls,cutoff):
    xy,merged=retain(calls,cutoff)
    refs=np.array([pt for _,pt in events]).reshape(-1,3);roles=np.array([k for k,_ in events]); ds=cdist(xy,refs)
    near=ds<=200;ships=roles=='ship'; candidates=near[:,ships]; distance=ds[:,ships]; claimed=set()
    for neighbors,delta in zip(candidates,distance):
        free=[int(i) for i in np.where(neighbors)[0] if i not in claimed]
        if free:claimed.add(min(free,key=lambda k:delta[k]))
    greedy=len(claimed);maximum=cardinality(candidates);possible=candidates.any(1)
    ignored=int(np.sum(~possible & near[:,roles=='uncertain'].any(1)))
    no_source=int(np.sum(~near.any(1)))
    explicit=int(np.sum(~possible & ~near[:,roles=='uncertain'].any(1) & near[:,roles=='nonship'].any(1)))
    dups=int(possible.sum())-maximum
    return dict(raw_calls=len(xy)+merged,merged_cross_chart=merged,retained=len(xy),
                ship_refs=int(ships.sum()),greedy_tp=greedy,maximum_tp=maximum,minimum_fn=int(ships.sum())-maximum,
                no_reference_within_200m=no_source,explicit_nonship=explicit,ignored=ignored,
                minimum_duplicates=dups,minimum_benchmark_fp=no_source+explicit+dups,
                duplicate_plus_explicit_even_if_all_no_ref_reclassified=dups+explicit,
                references_with_any_call=int(candidates.any(0).sum()),calls_near_multiple_ships=int(np.sum(candidates.sum(1)>1)))


def optimal_curve(truth,geos,area):
    ranked=[];total=0
    for scene,ev in truth.items():
        role=np.array([k for k,_ in ev]);refs=cKDTree([pt for _,pt in ev]); calls=sorted(geos[scene],key=lambda r:-r[0])
        pts=np.array([pt for _,pt,_ in calls]).reshape(-1,3);tree=cKDTree(pts);merged=set()
        for j,(v,pt,patch) in enumerate(calls):
            if j in merged:continue
            merged.update(k for k in tree.query_ball_point(pt,75) if k>j and calls[k][2]!=patch)
            neighbor=refs.query_ball_point(pt,200);ship=[(scene,k) for k in neighbor if role[k]=='ship']
            ignore=not ship and any(role[k]=='uncertain' for k in neighbor)
            ranked.append((v,ship,ignore))
        total+=int((role=='ship').sum())
    ranked.sort(key=lambda r:-r[0]);owner={};candidates=[];ignored=0;best=None;first=None
    # Incremental augmenting paths attain maximum cardinality at every score prefix.
    def augment(call,seen):
        for ref in candidates[call]:
            if ref in seen:continue
            seen.add(ref)
            if ref not in owner or augment(owner[ref],seen):
                owner[ref]=call;return True
        return False
    for i,(score,ships,skip) in enumerate(ranked):
        candidates.append(ships);ignored+=int(skip);augment(i,set())
        if i+1<len(ranked) and ranked[i+1][0]==score:continue
        tp=len(owner);fp=i+1-ignored-tp
        point=dict(threshold=score,tp=tp,minimum_fp=fp,fn=total-tp,precision=tp/(tp+fp) if (tp+fp) else None,recall=tp/total)
        if tp+fp and tp/(tp+fp)>=.9 and fp<=area/1000 and (best is None or tp>best['tp']):best=point
        if tp/total>=.8 and first is None:first=point
        if first is not None and fp>area/1000:break
    return dict(first80=first,best_budget=best)


def run(a):
    root=a.root; eng=root/'engineering_local'; first=verify_table(root)
    pieces={str(v['properties']['id']):prep(shape(v['geometry'])) for v in read(eng/'val_searchable.geojson')['features']}
    jobs=[('physics_history','first80',root/'polarimetric_rerank/private/filtered_1.json',root/'polarimetric_rerank/ground_physics_history_ne.json',root/'polarimetric_rerank/ground_physics_history_gshhg.json'),
          ('moco_vh','best_budget',root/'foundation_rerank/private/moco_vh.json',root/'foundation_rerank/ground_moco_vh_ne.json',root/'foundation_rerank/ground_moco_vh_full.json')]
    out={}
    for domain,water in [('ne','val_searchable_water.geojson'),('gshhg','val_water_gshhg_full.geojson')]:
        regs={v['properties']['product']:prep(shape(v['geometry'])) for v in read(eng/water)['features']}
        truth=reference_by_product(eng/'SLCvalidation.csv',regs);out[domain]={}
        for name,point,path,base,sens in jobs:
            fixed=read(base)[point]['threshold'];saved=read(base if domain=='ne' else sens)
            assert saved[point]['threshold']==fixed
            gs=geocode(SimpleNamespace(validation=root/'weak_ranking/val_private',safe=eng/'safe_annotations',predictions=path,format='projected'),regs,pieces)
            scenes={s:compare(truth[s],gs[s],fixed) for s in regs}
            totals={k:sum(v[k] for v in scenes.values()) for k in next(iter(scenes.values()))}
            p=saved[point];assert (totals['greedy_tp'],totals['explicit_nonship'],totals['no_reference_within_200m'])==(p['tp'],p['breakdown'].get('explicit_nonship',0),p['breakdown'].get('unmatched',0))
            assert totals['retained']==p['tp']+p['fp']+p['breakdown'].get('ignored',0)
            assert totals['minimum_benchmark_fp']==p['fp']-(totals['maximum_tp']-p['tp'])
            assert totals['maximum_tp']>=totals['greedy_tp']
            optimal=optimal_curve(truth,gs,saved['area_km2'])
            out[domain][name]=dict(point=point,threshold=fixed,scenes=scenes,totals=totals,optimal_prefix_workpoints=optimal)
    a.out.write_text(json.dumps(dict(table=first,split_scope=split_scope(root),threshold_checks=out),indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);run(p.parse_args())
