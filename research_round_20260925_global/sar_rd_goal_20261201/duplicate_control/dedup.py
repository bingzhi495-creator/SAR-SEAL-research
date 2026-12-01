"""Train-only choice of same-chart model-side NMS in metres. Keep the evaluation NMS separate."""
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'polarimetric_rerank'));sys.path.insert(0,str(ROOT/'historical_context'))
from rerank_physics import extract,fit,score,training_targets
from suppress import History,corners,project_box,xyz


def read(path):return json.loads(path.read_text(encoding='utf8'))


@dataclass
class Call:
    score:float
    pos:np.ndarray
    chip:str
    box:list
    index:int


def iou(a,b):
    wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]));inter=wh.prod()
    return inter/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def select(calls,radius,overlap):
    if not radius:return calls
    ranked=sorted(calls,key=lambda c:-c.score); surviving=defaultdict(list);kept=[]
    for c in ranked:
        if any(np.linalg.norm(c.pos-p.pos)<=radius and (not overlap or iou(c.box,p.box)>=.05) for p in surviving[c.chip]):continue
        kept.append(c);surviving[c.chip].append(c)
    return kept


def assign(truth,calls):
    ranked=sorted(calls,key=lambda c:-c.score); pts=np.array([r.pos for r in ranked]).reshape(-1,3)
    ref=cKDTree(np.array([x[1] for x in truth]).reshape(-1,3));tree=cKDTree(pts);used={};merged=set();out=[]
    for j,c in enumerate(ranked):
        if j in merged:continue
        merged.update(k for k in tree.query_ball_point(c.pos,75) if k>j and ranked[k].chip!=c.chip)
        near=sorted(ref.query_ball_point(c.pos,200),key=lambda k:np.linalg.norm(c.pos-truth[k][1]));ss=[k for k in near if truth[k][0]=='ship']
        hit=next((k for k in ss if k not in used),None);sep=None
        if hit is not None: tag='tp';used[hit]=c
        elif ss:
            tag='duplicate';hit=ss[0];sep=float(np.linalg.norm(c.pos-used[hit].pos))
        elif any(truth[k][0] in ('unknown','uncertain') for k in near):tag='ignored'
        elif any(truth[k][0]=='nonship' for k in near):tag='explicit_nonship'
        else:tag='unmatched'
        out.append((c.score,tag,hit,sep))
    return out


def info(rows,threshold):
    rows=[r for r in rows if r[0]>=threshold]
    return {r[2] for r in rows if r[1]=='tp'},[r[3] for r in rows if r[1]=='duplicate']


def distances(values):
    a=np.asarray(values);cut=[0,25,50,75,100,150,200,300,400,np.inf]
    return dict(n=len(a),edges_m=['0','25','50','75','100','150','200','300','400','inf'],bins=np.histogram(a,cut)[0].tolist(),
                median=float(np.median(a)) if len(a) else None,p90=float(np.percentile(a,90)) if len(a) else None)


def neighbors(ref):
    ids=[j for j,r in enumerate(ref) if r[0]=='ship'];pts=np.array([ref[j][1] for j in ids]).reshape(-1,3)
    if len(ids)<2:return set()
    tree=cKDTree(pts);ds,_=tree.query(pts,k=2)
    return {j for j,d in zip(ids,ds[:,1]) if d<=400}


def chosen_training(root,summary):
    records=read(root/'phase_adapt/train_private/records_private.json');p=read(root/'foundation_rerank/private/train_proposals.json')
    ids=sorted(p,key=int);scene={r['id']:r['scene'] for r in records}; flights=sorted(set(scene.values())); assert len(flights)==10 and len(p)==240
    x,valid,owner=extract(ids,p,root/'detector_local/phase_vv_train',root/'phase_adapt/train_private');orig=np.concatenate([p[k]['scores'] for k in ids]);
    labels=training_targets(records,p);roles=np.concatenate([labels[k] for k in ids]);flight=np.array([scene[k] for k in owner]);oof=np.zeros(len(orig))
    for s in flights:
        mask=flight==s;scale,m=fit(x,roles,valid&~mask);oof[mask]=score(x[mask],scale,m,orig[mask],valid[mask])
    catalog=read(root/'historical_context/private/catalog_private.json');hist={s:History({k:v for k,v in catalog.items() if k!=s},s) for s in flights}
    ref=defaultdict(list);raw=defaultdict(list);maprec={r['id']:r for r in records};oi=0
    for k in ids:
        row=maprec[k];s=scene[k];xml=Path(row['xml']);_,lat,lon=corners(xml); objs=ET.parse(xml).getroot().findall('.//List_of_ships/Ship')
        for meta,ship in zip(row['objects'],objs):
            pt=xyz(float(ship.findtext('Centroid_Position/Latitude')),float(ship.findtext('Centroid_Position/Longitude')))
            ref[s].append((meta['role'],pt,meta['event']))
        coords=[project_box(b,lat,lon) for b in p[k]['boxes']];prev=hist[s].counts(np.array(coords).reshape(-1,3))
        for j,pt in enumerate(coords):
            if prev[j]==0:raw[s].append(Call(oof[oi+j],pt,k,p[k]['boxes'][j],j))
        oi+=len(coords)
    assert oi==len(orig)
    for s,lst in ref.items():assert len({r[2] for r in lst})==len(lst)
    base={s:assign(ref[s],raw[s]) for s in flights}; th={}
    for s,rows in base.items():
        hits=[r[0] for r in rows if r[1]=='tp'];goal=int(np.ceil(.8*sum(r[0]=='ship' for r in ref[s])))
        th[s]=hits[goal-1] if len(hits)>=goal else -1.
    conds=[(0,False)]+[(r,b) for r in (50,100,150) for b in (True,False)]; alternatives=[]
    for radius,overlap in conds:
        per={}
        for s in flights:
            trial=assign(ref[s],select(raw[s],radius,overlap)); a,d0=info(base[s],th[s]);b,d1=info(trial,th[s]);aa,_=info(base[s],-1);bb,_=info(trial,-1)
            nearby=neighbors(ref[s]);per[s]=dict(baseline_at80_or_all=th[s],baseline_hits=len(a),lost_at_fixed=len(a-b),gained_at_fixed=len(b-a),lost_at_all=len(aa-bb),
                adjacent_annotated_ships=len(nearby),lost_adjacent_fixed=len((a-b)&nearby),lost_adjacent_all=len((aa-bb)&nearby),
                duplicates_before=len(d0),duplicates_after=len(d1),reduction=(len(d0)-len(d1))/len(d0) if d0 else 0.)
        alternatives.append(dict(radius_m=radius,require_iou=overlap,macro_reduction=float(np.mean([v['reduction'] for v in per.values()])),
                feasible=all(v['lost_at_fixed']==0 and v['lost_at_all']==0 for v in per.values()),per_train_flight=per))
    selected=max([r for r in alternatives if r['feasible']],key=lambda r:(r['macro_reduction'],-r['radius_m'],r['require_iou']))
    d=[sep for s in flights for sep in info(base[s],th[s])[1]]
    out=dict(n_chips=len(ids),n_train_candidates=len(orig),after_past_nonship_filter=sum(map(len,raw.values())),training_context='leave-one-acquisition-out polarimetric ranks',
             original_duplicate_separation_m=distances(d),alternatives=alternatives,selected={k:selected[k] for k in ('radius_m','require_iou','macro_reduction')})
    summary.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');return out['selected']


def apply_validation(root,rule,out):
    pred=read(root/'polarimetric_rerank/private/filtered_1.json'); keys=sorted(pred,key=int);assert len(keys)==311
    filtered={}
    for k in keys:
        p=pred[k];_,lat,lon=corners(root/f'weak_ranking/val_private/DB_OPENSAR_VD_{k}.xml')
        calls=[Call(s,project_box(b,lat,lon),k,b,j) for j,(s,b) in enumerate(zip(p['scores'],p['boxes']))]
        take=sorted(c.index for c in select(calls,rule['radius_m'],rule['require_iou']))
        filtered[k]={key:[p[key][i] for i in take] for key in ('boxes','scores')}
    out.write_text(json.dumps(filtered,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('training_summary',type=Path);p.add_argument('validation_output',type=Path)
    p.add_argument('--diagnostic-output',type=Path)
    args=p.parse_args();rule=chosen_training(args.root,args.training_summary);print('Training choice',rule,flush=True);apply_validation(args.root,rule,args.validation_output)
    if args.diagnostic_output:
        apply_validation(args.root,dict(radius_m=50,require_iou=True),args.diagnostic_output)
