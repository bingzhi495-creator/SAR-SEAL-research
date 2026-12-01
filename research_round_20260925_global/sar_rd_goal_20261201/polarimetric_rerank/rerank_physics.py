"""Rerank unchanged blind proposals with local dual-polarization scattering summaries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'foundation_rerank'))
from rerank import training_targets


FIELDS=['original_logit','log_width','log_height']+[f'{p}_{f}' for p in ('vv','vh') for f in
        ('median_contrast_db','p95_contrast_db','top10_power_fraction','bright_elongation')]+['target_minus_ring_vv_vh_db','vv_vh_db_correlation']


def amplitudes(path):
    a=np.load(path,allow_pickle=False)
    if a.shape!=(512,512) or not np.isfinite(a).all() or (a<0).any(): raise ValueError(path.name)
    return a


def feature(box,score,vv,vh):
    x1,y1,x2,y2=box
    w,h=x2-x1,y2-y1
    if w<=0 or h<=0:raise ValueError('Empty input box')
    cx,cy=(x1+x2)/2,(y1+y2)/2
    hw,hh=max(16,1.25*w),max(16,1.25*h)
    l,r=max(0,int(np.floor(cx-hw))),min(512,int(np.ceil(cx+hw)))
    t,b=max(0,int(np.floor(cy-hh))),min(512,int(np.ceil(cy+hh)))
    yy,xx=np.ogrid[t:b,l:r]
    inside=(xx+.5>=x1)&(xx+.5<=x2)&(yy+.5>=y1)&(yy+.5<=y2)
    v=vv[t:b,l:r];u=vh[t:b,l:r];ok=(v>0)&(u>0)
    ring=ok&~inside; core=ok&inside
    clipped=np.clip(score,1e-8,1-1e-8)
    out=[np.log(clipped/(1-clipped)),np.log(max(1,w)),np.log(max(1,h))]
    if core.sum()<8 or ring.sum()<8:return out+[0.]*(len(FIELDS)-3),False
    xy=np.stack(np.where(core),axis=1); db=[]; diff=[]
    for a in (v,u):
        inner=20*np.log10(a[core]); bg=np.median(20*np.log10(a[ring])); db.append(inner)
        med,q90,q95,q99=np.percentile(inner,[50,90,95,99]); diff.append(med-bg)
        power=10**(np.minimum(inner-q99,0)/10)
        k=max(1,int(np.ceil(.1*len(power)))); topfrac=np.partition(power,-k)[-k:].sum()/power.sum()
        bright=inner>=q90
        coords=xy[bright];weights=power[bright];center=np.average(coords,axis=0,weights=weights)
        centered=coords-center
        scatter=(centered*weights[:,None]).T@centered/weights.sum()
        e=np.linalg.eigvalsh(scatter)
        elong=(e[1]-e[0])/(e[1]+e[0]+1.)
        out.extend([med-bg,q95-bg,topfrac,elong])
    corr=0 if min(np.std(d) for d in db)<1e-6 else np.corrcoef(*db)[0,1]
    out.extend([diff[0]-diff[1],corr]);return out,True


def extract(keys,proposals,vvroot,vhroot):
    values=[];valid=[]; owners=[]
    for k in keys:
        vv=amplitudes(vvroot/(k+'.npy'));vh=amplitudes(vhroot/(k+'.npy'))
        if len(proposals[k]['boxes'])!=len(proposals[k]['scores']): raise ValueError('Candidate mismatch')
        for box,s in zip(proposals[k]['boxes'],proposals[k]['scores']):
            f,ok=feature(box,s,vv,vh);values.append(f);valid.append(ok);owners.append(k)
    x=np.array(values)
    if not np.isfinite(x).all():raise ValueError('Nonfinite feature')
    return x,np.array(valid),np.array(owners)


def fit(x,role,mask):
    mask=mask&(role!='ignore');r=role[mask];y=r=='ship';g=np.where(y,'ship',np.where(r=='nonship','nonship','other'))
    w=np.empty(len(g))
    for tag,frac in [('ship',.5),('nonship',.25),('other',.25)]:
        count=np.count_nonzero(g==tag)
        if not count:raise ValueError('Training split lacks required class')
        w[g==tag]=frac*len(g)/count
    s=StandardScaler().fit(x[mask]);m=LogisticRegression(C=.05,solver='liblinear',max_iter=1000,random_state=43)
    m.fit(s.transform(x[mask]),y,sample_weight=w);return s,m


def score(data,s,m,original,valid):
    scores=np.asarray(original).copy()
    if valid.any():scores[valid]=m.predict_proba(s.transform(data[valid]))[:,1]
    return scores


def replace_scores(keys,props,flat):
    offset=0; out={}
    for k in keys:
        n=len(props[k]['scores']);out[k]={'boxes':props[k]['boxes'],'scores':flat[offset:offset+n].tolist()};offset+=n
    if offset!=len(flat):raise ValueError('Score length mismatch')
    return out


def locked_scores(selected, original, physics):
    if selected == 'original':
        return original
    if selected == 'physics':
        return physics
    raise ValueError('Unrecognized training selection')


def ap(records,props):
    labels=training_targets(records,props)
    scores=np.concatenate([props[r['id']]['scores'] for r in records]);tags=np.concatenate([labels[r['id']] for r in records]); keep=tags!='ignore'
    y=tags[keep]=='ship'; total=sum(o['role']=='ship' for r in records for o in r['objects'])
    return float(average_precision_score(y,scores[keep])*y.sum()/total) if total and y.any() else 0.


def run(a):
    records=json.loads(a.records.read_text());ptr=json.loads(a.train_proposals.read_text())
    keys=sorted(ptr,key=int); scenes={r['id']:r['scene'] for r in records};products=sorted(set(scenes.values()))
    if len(keys)!=240 or len(products)!=10 or set(keys)!=set(scenes):raise ValueError('Wrong training cohort')
    x,valid,owner=extract(keys,ptr,a.vv_train,a.vh_train)
    orig=np.concatenate([ptr[k]['scores'] for k in keys]); labels=training_targets(records,ptr);role=np.concatenate([labels[k] for k in keys])
    flights=np.array([scenes[k] for k in owner]); folds={}
    for p in products:
        held=flights==p;s,m=fit(x,role,valid&~held);subkeys=[k for k in keys if scenes[k]==p];rows=[r for r in records if r['scene']==p]
        z=score(x[held],s,m,orig[held],valid[held]);proposals=replace_scores(subkeys,ptr,z)
        folds[p]={'original_ap':ap(rows,ptr),'physics_ap':ap(rows,proposals),'ship_events':sum(o['role']=='ship' for r in rows for o in r['objects'])}
    av0=np.mean([r['original_ap'] for r in folds.values()]);av1=np.mean([r['physics_ap'] for r in folds.values()]); selected='physics' if av1-av0>=.005 else 'original'
    s,m=fit(x,role,valid);report=dict(seed=43,n_train_charts=240,n_train_proposals=len(x),n_train_insufficient_ring=int((~valid).sum()),
                  train_roles=dict(Counter(role)),mean_ap_original=av0,mean_ap_physics=av1,selected=selected,
                  cv=folds,standardized_coefficients=dict(zip(FIELDS,m.coef_[0])),intercept=float(m.intercept_[0]))
    a.summary.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Train lock',selected,av0,av1,flush=True)
    pv=json.loads(a.val_proposals.read_text());vk=sorted(pv,key=int)
    if len(vk)!=311 or set(vk)&set(keys):raise ValueError('Wrong validation chart set')
    v,ok,_=extract(vk,pv,a.vv_val,a.vh_val);base=np.concatenate([pv[k]['scores'] for k in vk]);new=score(v,s,m,base,ok)
    a.out.write_text(json.dumps(replace_scores(vk,pv,locked_scores(selected,base,new)),separators=(',',':')),encoding='utf8')
    report.update(n_validation_charts=311,n_validation_candidates=len(v),n_validation_insufficient_ring=int((~ok).sum()))
    a.summary.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8');print('Validation predictions',len(v),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('records','train-proposals','val-proposals','vv-train','vh-train','vv-val','vh-val','summary','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
