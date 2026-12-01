"""Classify independently adjudicated emitted candidates; calibrate cutoffs in training acquisitions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits


def read(p):return json.loads(p.read_text(encoding='utf8'))


def perm(records):
    idx=np.arange(len(records))
    for scene in sorted({r['scene'] for r in records}):
        items=[i for i,r in enumerate(records) if r['scene']==scene]
        seq=sorted(items,key=lambda i:hashlib.sha256(('ring43:'+str(records[i]['event'])).encode()).digest())
        idx[seq]=np.roll(seq,1) if len(seq)>1 else -1
    return idx


def cutoff(y,s):
    pos=np.sort(np.asarray(s)[np.asarray(y)==1])[::-1]
    return float(pos[int(np.ceil(.8*len(pos)))-1])


def metrics(y,s,t):
    y=np.asarray(y);z=np.asarray(s)>=t;p=y==1;n=y==0;tp=int(sum(z&p));fp=int(sum(z&n));fn=int(p.sum()-tp);tn=int(n.sum()-fp)
    sens=tp/(tp+fn) if tp+fn else None;spec=tn/(tn+fp) if tn+fp else None
    return dict(ship=int(p.sum()),nonship=int(n.sum()),auroc=float(roc_auc_score(y,s)) if p.any() and n.any() else None,
        ap=float(average_precision_score(y,s)) if p.any() else None,tp=tp,fp=fp,tn=tn,fn=fn,sensitivity=sens,specificity=spec,
        precision=tp/(tp+fp) if tp+fp else None)


def reduced(z,fit_):
    emb=[]
    for x in z:
        pca=PCA(n_components=min(16,fit_.sum()-1,x.shape[1]),whiten=True,svd_solver='randomized',random_state=43)
        pca.fit(x[fit_]);emb.append(pca)
    return emb


def design(z,transforms,kind,permutation):
    core=transforms[0].transform(z[0]);ring=transforms[1].transform(z[1]);
    if kind=='core':ring=np.zeros_like(ring)
    elif kind=='shuffled':
        ring=ring[permutation].copy();ring[permutation<0]=0
    return np.column_stack((core,ring))


def run(root):
    p=root/'candidate_identity';local=p/'private';tr=read(local/'train.json'); flights=np.array([r['scene'] for r in tr]);y=np.array([r['label'] for r in tr]);prods=sorted(set(flights));assert len(prods)==10
    feat=np.load(local/'train_features.npz',allow_pickle=False);sh=perm(tr);conds=('core','real','shuffled');locked={};models={};oof={}
    for pol in ('vh','dual'):
        views=(feat['core_'+pol],feat['ring_'+pol]);oof.update({pol+'_'+k:np.empty(len(y)) for k in conds})
        for held in prods+[None]:
            keep=flights!=held if held else np.ones(len(y),bool);test=~keep;proj=reduced(views,keep)
            for kind in conds:
                name=pol+'_'+kind;x=design(views,proj,kind,sh);m=LogisticRegression(C=.1,solver='liblinear',class_weight='balanced',random_state=43,max_iter=1500)
                m.fit(x[keep],y[keep]);
                if held:oof[name][test]=m.predict_proba(x[test])[:,1]
                else:models[name]=m,proj,pol,kind
    oof['original_detector']=np.array([r['detector_score'] for r in tr]);
    for name,s in oof.items():
        t=cutoff(y,s);locked[name]=dict(threshold=t,calibration_scope='existing_detector_on_training_candidates' if name=='original_detector' else 'acquisition_out_of_fold_for_new_head',training_metrics=metrics(y,s,t))
    (p/'train_lock.json').write_text(json.dumps(locked,indent=2)+'\n',encoding='utf8')
    result={}
    for split in ('val','weak'):
        rec=read(local/(split+'.json'));fs=np.load(local/(split+'_features.npz'),allow_pickle=False);sc=np.array([r['scene'] for r in rec]);sw=perm(rec);ys=np.array([r['label'] for r in rec]);res={}
        for name,t0 in locked.items():
            t=t0['threshold'];
            if name=='original_detector':value=np.array([r['detector_score'] for r in rec])
            else:
                m,proj,pol,kind=models[name];features=design((fs['core_'+pol],fs['ring_'+pol]),proj,kind,sw);value=m.predict_proba(features)[:,1]
            if split=='val':
                per={s:metrics(ys[sc==s],value[sc==s],t) for s in sorted(set(sc))};res[name]=dict(pooled=metrics(ys,value,t),by_acquisition=per,
                    passes_applicability=all(v['ship']>=10 and v['nonship']>=10 and v['auroc']>=.8 and v['sensitivity']>=.8 and v['specificity']>=.8 for v in per.values()))
            else:res[name]=dict(n=len(rec),selected=int((value>=t).sum()),selection_fraction=float(np.mean(value>=t)),known_negative_status=None)
        result[split]=res
    (p/'classification_val.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    with threadpool_limits(limits=3):run(p.parse_args().root)
