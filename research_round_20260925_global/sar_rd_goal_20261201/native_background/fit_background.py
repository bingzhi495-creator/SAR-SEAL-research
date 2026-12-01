"""Matched physical rerankers: verified nonships versus a half replacement with empty-chart hard returns."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'polarimetric_rerank'))
from rerank_physics import FIELDS,extract,score,training_targets,replace_scores


def read(f):return json.loads(f.read_text(encoding='utf8'))


def groups_for_training(keys,proposals,scene,tags,valid,role):
    groups=defaultdict(list);offset=0
    for k in keys:
        n=len(proposals[k]['scores']); idx=[j for j in range(n) if valid[offset+j] and tags[offset+j]==role]
        ranked=sorted(idx,key=lambda j:-proposals[k]['scores'][j])[:4]
        for j in ranked:groups[scene[k]].append((k,j,offset+j))
        offset+=n
    def key(row):return hashlib.sha256(f'native-background-rank-43:{row[0]}:{row[1]}'.encode()).digest()
    return {s:[i for _,_,i in sorted(rows,key=key)] for s,rows in groups.items()}


def pools(strong,weak,scenes):
    first=[];shared=[];replacement=[];by={}
    for s in sorted(scenes):
        p,q=strong.get(s,[]),weak.get(s,[]);m=min(64,len(p),2*len(q));m-=m%2
        first+=p[:m];shared+=p[:m//2];replacement+=q[:m//2]
        by[s]=dict(available_explicit_top4=len(p),available_native_top4=len(q),matched_negative_slots=m,
                   shared_explicit=m//2,replaced_with_native=m//2)
    return np.array(first,int),np.array(shared,int),np.array(replacement,int),by


def run(root):
    directory=root/'native_background';h=directory/'private';rec=read(root/'phase_adapt/train_private/records_private.json');sc={r['id']:r['scene'] for r in rec}
    props=read(root/'foundation_rerank/private/train_proposals.json'); ids=sorted(props,key=int);nr=read(h/'cohort.json');native=read(h/'native_predictions.json'); nk=sorted(native,key=int)
    if len(nk)!=240 or len(ids)!=240 or set(nk)&set(ids) or set(nr)!=set(nk):raise ValueError('Unexpected chart overlap or missing cohort')
    x,v,owner=extract(ids,props,root/'detector_local/phase_vv_train',root/'phase_adapt/train_private');n,nv,nowner=extract(nk,native,h/'projection_vv',h/'projection_vh')
    label=training_targets(rec,props);tag=np.concatenate([label[k] for k in ids]); strong=groups_for_training(ids,props,sc,tag,v,'nonship')
    weak=groups_for_training(nk,native,nr,np.full(len(n),'weak'),nv,'weak');full,sub,extra,bys=pools(strong,weak,set(sc.values()))
    if not len(full) or len(full)!=len(sub)+len(extra):raise ValueError('Unequal handoff between pools')
    pos=x[(tag=='ship')&v];other=x[np.isin(tag,['duplicate','background'])&v]
    scaler=StandardScaler().fit(x[v&(tag!='ignore')]); weights=[.50,.25,.25]
    models={};roles={}
    for name,difficult in [('explicit',x[full]),('mixed',np.concatenate([x[sub],n[extra]]))]:
        blocks=[pos,difficult,other]; X=np.concatenate(blocks); y=np.r_[np.ones(len(pos)),np.zeros(len(difficult)+len(other))]
        w=np.concatenate([np.full(len(a),w*len(X)/len(a)) for a,w in zip(blocks,weights)])
        model=LogisticRegression(C=.05,solver='liblinear',random_state=43,max_iter=1000)
        model.fit(scaler.transform(X),y,sample_weight=w);models[name]=model
        roles[name]=dict(positive=len(pos),hard_explicit=len(full) if name=='explicit' else len(sub),hard_native=0 if name=='explicit' else len(extra),
             shared_preexisting_weak_and_duplicate=len(other),total=len(X),feature_count=len(FIELDS),standardized_coefficients=dict(zip(FIELDS,model.coef_[0])),
             intercept=float(model.intercept_[0]))
    out=dict(seed=43,common_chart_count=len(ids),new_weak_chart_count=len(nk),n_native_charts_with_no_candidate=sum(not native[k]['scores'] for k in nk),
             new_raw_proposals=len(n),new_usable_proposals=int(nv.sum()),used_distinct_weak_charts=len(set(nowner[extra])),
             native_raw_proposals_per_scene=dict(Counter(nr[k] for k in nowner)),training_role_counts=dict(Counter(tag)),strata=bys,models=roles)
    dest=directory/'fit.json';dest.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('Locked paired train heads',len(full),len(extra),flush=True)
    val=read(root/'focused_adapt/private/phase_predictions.json');vid=sorted(val,key=int);assert len(vid)==311 and not (set(ids)|set(nk))&set(vid)
    vx,ok,_=extract(vid,val,root/'detector_local/phase_vv_val',root/'detector_local/phase_val');base=np.concatenate([val[k]['scores'] for k in vid])
    for name,model in models.items():
        rz=score(vx,scaler,model,base,ok);changed=replace_scores(vid,val,rz)
        (h/(name+'.json')).write_text(json.dumps(changed,separators=(',',':')),encoding='utf8')
    out.update(validation_count=len(vid),validation_proposals=len(vx),validation_missing_features=int((~ok).sum()))
    dest.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
