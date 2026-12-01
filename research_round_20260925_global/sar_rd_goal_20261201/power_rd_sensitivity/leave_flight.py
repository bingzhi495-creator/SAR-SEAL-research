"""Refit the fixed dual-power scoring head with each training flight omitted and reuse the two cutoffs."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import spearmanr
from shapely.geometry import shape
from shapely.prepared import prep

STUDY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY));sys.path.insert(0,str(STUDY/'polarimetric_rerank'));sys.path.insert(0,str(STUDY/'historical_context'))
from rerank_physics import extract,fit,score,training_targets,replace_scores
from score_ground import geocode,mark_scene,metrics,reference_by_product
from suppress import project_box,History

CUTS={'coverage':0.6088640761558504,'strict':0.989482277399722}


def read(p):return json.loads(p.read_text(encoding='utf8'))


def inputs(root):
    w=root/'power_rd_dual/private'; rec=read(root/'phase_adapt/train_private/records_private.json'); owner={r['id']:r['scene'] for r in rec}
    tr=read(w/'train_boxes.json');keys=sorted(tr,key=int);scenes=sorted(set(owner.values()));assert len(keys)==240 and len(scenes)==10 and set(keys)==set(owner)
    x,valid,chart=extract(keys,tr,w/'images_vv_train',w/'images_vh_train');labels=training_targets(rec,tr);roles=np.concatenate([labels[k] for k in keys]);train_scene=np.array([owner[k] for k in chart]);
    heads={};status={}
    for drop in [None]+scenes:
        use=valid if drop is None else valid&(train_scene!=drop);scaler,model=fit(x,roles,use);heads[drop]=(scaler,model)
        status[drop]=dict(n_chips=len({k for k in chart[use]}),n_train_flights=len(set(train_scene[use])),train_proposals=int(use.sum()),role_counts=dict(Counter(roles[use])))
    val=read(root/'power_rd_projection/private/ridge.json');vk=sorted(val,key=int);assert len(vk)==311 and not set(vk)&set(keys)
    xv,ok,vchart=extract(vk,val,w/'images_vv_val',root/'power_rd_projection/private/ridge');raw=np.concatenate([val[k]['scores'] for k in vk])
    predictions={key:score(xv,*model,raw,ok) for key,model in heads.items()}
    saved=read(w/'dual.json');published=np.concatenate([saved[k]['scores'] for k in vk]);assert len(published)==16431
    recomputed=predictions[None];deviation=float(np.max(np.abs(published-recomputed)));assert deviation<1e-9
    for cut in CUTS.values():
        # A roundoff-sized difference at a published cutoff is logged, and the published full scores serve as the comparator.
        status[None].setdefault('recomputed_boundary_count_difference',{})[str(cut)]=int(np.sum(published>=cut)-np.sum(predictions[None]>=cut))
    predictions[None]=published
    return val,vk,predictions,status,deviation,recomputed


def history(root,vk,val,folds):
    w=root/'power_rd_dual/private'; catalog=read(root/'historical_context/private/catalog_private.json');indices=[];flights=[]
    for k in vk:
        with np.load(w/'packs_vv_val'/(k+'.npz'),allow_pickle=False) as bundle:xml=ET.fromstring(str(bundle['header'].item()))
        s=xml.findtext('SARData/SARProduct');c=xml.find('ProcessingData/Corner_Coord');lat=np.fromstring(c.findtext('Latitude'),sep=' ');lon=np.fromstring(c.findtext('Longitude'),sep=' ')
        indices.extend(project_box(b,lat,lon) for b in val[k]['boxes']);flights.extend([s]*len(val[k]['scores']))
    pos=np.array(indices);sc=np.array(flights);keep={}
    for omitted in folds:
        archive={p:items for p,items in catalog.items() if p!=omitted};m=np.ones(len(sc),bool)
        for s in set(flights):
            rows=sc==s;m[rows]=np.array(History(archive,s).counts(pos[rows]))==0
        keep[omitted]=m
    # The full catalogue must produce the same boxes as the registered full-data policy.
    orig=read(w/'dual_history.json');offset=0
    for k in vk:
        total=len(val[k]['boxes']);take=np.flatnonzero(keep[None][offset:offset+total]);assert orig[k]['boxes']==[val[k]['boxes'][i] for i in take];offset+=total
    return sc,keep


def geo_layout(root,val,keys):
    e=root/'engineering_local';ch={str(v['properties']['id']):prep(shape(v['geometry'])) for v in read(e/'val_searchable.geojson')['features']};res={}
    # Carry source indices through the unchanged geocoder to reuse fixed positions across all score permutations.
    n=sum(len(val[k]['scores']) for k in keys); sentinel=replace_scores(keys,val,np.arange(n))
    with TemporaryDirectory() as d:
        f=Path(d)/'chart_order.json';f.write_text(json.dumps(sentinel),encoding='utf8')
        for domain,w in [('ne','val_searchable_water.geojson'),('gshhg','val_water_gshhg_full.geojson')]:
            seas=read(e/w)['features'];regions={v['properties']['product']:prep(shape(v['geometry'])) for v in seas};area={v['properties']['product']:v['properties']['area_km2'] for v in seas}
            truth=reference_by_product(e/'SLCvalidation.csv',regions);geo=geocode(SimpleNamespace(predictions=f,format='projected',validation=root/'weak_ranking/val_private',safe=e/'safe_annotations'),regions,ch)
            res[domain]=(truth,area,geo)
    return res


def evaluate(layout,pred,keep):
    truth,areas,geo=layout;mc=defaultdict(dict)
    for s,raw in geo.items():
        filtered=[(float(pred[int(i)]),pos,chart) for i,pos,chart in raw if keep[int(i)] and pred[int(i)]>=CUTS['coverage']]
        tagged,_=mark_scene(truth[s],filtered)
        for name,cut in CUTS.items():mc[name][s]=Counter(k for v,k in tagged if v>=cut)
    counts={s:sum(t[0]=='ship' for t in records) for s,records in truth.items()};res={}
    for name,t in CUTS.items():
        items=mc[name];overall=metrics(sum(items.values(),Counter()),sum(counts.values()),sum(areas.values()),t)
        res[name]={'pooled':overall,'acquisitions':{s:metrics(items[s],counts[s],areas[s],t) for s in truth}}
    return res


def run(root,out):
    val,keys,preds,status,deviation,recomputed=inputs(root);flight,policies=history(root,keys,val,list(preds));layouts=geo_layout(root,val,keys);all_keep=np.ones(len(flight),bool);base=preds[None];results={}
    for dropped,p in preds.items():
        rank={}
        for s in ['all']+sorted(set(flight)):
            m=all_keep if s=='all' else flight==s
            rank[s]=dict(rank_correlation=float(spearmanr(p[m],base[m]).statistic),median_abs_score_difference=float(np.median(np.abs(p[m]-base[m]))),
                        mean_signed_score_difference=float(np.mean(p[m]-base[m])))
        modes={'no_history':all_keep,'fixed_history':policies[None]}
        if dropped:modes['omit_from_history_too']=policies[dropped]
        result={d:{k:evaluate(layout,p,keep) for k,keep in modes.items()} for d,layout in layouts.items()}
        results[dropped or 'all_training_flights']=dict(training=status[dropped],raw_candidate_rank=rank,min_abs_threshold_margin={k:float(np.min(np.abs(p-t))) for k,t in CUTS.items()},extra_retained_with_omitted_history=int(np.sum(policies[dropped]&~policies[None])),results=result)
    full=results['all_training_flights']['results'];w=root/'power_rd_dual'
    for d in layouts:
        for mode,filetag in [('fixed_history','dual_history'),('no_history','dual')]:
            saved=read(w/f'ground_{filetag}_{d}.json')
            for name,tag in [('coverage','first80'),('strict','best_budget')]:
                if saved[tag] and saved[tag]['threshold']==CUTS[name]:assert full[d][mode][name]['pooled']==saved[tag]
    roundoff_check={d:{mode:{cut:v['pooled'] for cut,v in evaluate(layout,recomputed,mask).items()} for mode,mask in [('fixed_history',policies[None]),('no_history',all_keep)]} for d,layout in layouts.items()}
    out.write_text(json.dumps(dict(fixed_thresholds=CUTS,full_refit_max_abs_score_difference=deviation,recomputed_baseline_roundoff_at_exact_thresholds=roundoff_check,comparisons=results),indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.study,a.out)
