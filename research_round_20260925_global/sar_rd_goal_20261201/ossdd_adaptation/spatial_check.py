"""Conditioned paired uncertainty across 1-km connected clusters of existing held-out candidates."""
from collections import Counter
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from adapt import BRANCHES,CACHE,EARLY,HELD,HERE,MODES,OLD,SEEDS,read,sha,table,write
from transfer import assess


def weighted(y,p,w):
    ix=np.argsort(-p,kind='stable');ends=np.r_[np.flatnonzero(np.diff(p[ix])),len(ix)-1]
    pos=np.cumsum(w[:,ix]*y[ix],axis=1)[:,ends];neg=np.cumsum(w[:,ix]*(1-y[ix]),axis=1)[:,ends]
    pp=np.pad(pos,((0,0),(1,0)))[:,:-1];nn=np.pad(neg,((0,0),(1,0)))[:,:-1]
    with np.errstate(divide='ignore',invalid='ignore'):
        auc=((pos+pp)*(neg-nn)).sum(1)/(2*pos[:,-1]*neg[:,-1]);prec=np.divide(pos,pos+neg,out=np.zeros_like(pos,dtype=float),where=(pos+neg)>0)
        ap=((pos-pp)*prec).sum(1)/pos[:,-1]
    bad=(pos[:,-1]==0)|(neg[:,-1]==0);auc[bad]=np.nan;ap[bad]=np.nan
    return np.stack((auc,ap),axis=1)


def connected(xyz):
    edges=cKDTree(xyz).query_pairs(1000,output_type='ndarray')
    mat=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(xyz),len(xyz)))
    return connected_components(mat,directed=False)[1]


def main():
    r=read(HERE/'results.json');lock=read(HERE/'training_lock.json');assert r['lock_sha256']==sha(HERE/'training_lock.json')
    rows=json.loads((OLD/'selection.json').read_text());held=[v for v in rows if v['day'] in HELD];early=[v for v in rows if v['day'] in EARLY]
    q=table(HELD);y=q['y'];xyz=np.stack([v['world'] for v in held]);base=np.array([v['base'] for v in held]);assert np.array_equal(q['base'],base)
    assert np.array_equal(y,[v['label'] for v in held]) and np.array_equal(q['day'],[v['day'] for v in held])
    nearest=cKDTree(np.stack([v['world'] for v in early])).query(xyz)[0];assert np.allclose(q['near_m'],nearest,atol=1e-9)
    masks={'pooled':np.ones(len(y),bool),'at_least_1km':nearest>=1000};groups={};checks=0
    pairs={}
    for mode in MODES:
        for branch in BRANCHES:pairs[f'{mode}_{branch}_minus_zero']=(f'{mode}_{branch}',f'{mode}_zero')
        pairs[f'{mode}_RD_minus_focused']=(f'{mode}_early_rd',f'{mode}_early_focused')
    for branch in BRANCHES:
        for neg in MODES[1:]:pairs[f'{branch}_true_minus_{neg}']=(f'true_{branch}',f'{neg}_{branch}')
    with np.load(CACHE/'target_scores.npz',allow_pickle=False) as f:
        for subset,m in masks.items():
            cluster=connected(xyz[m]);counts=np.bincount(cluster);k=len(counts);yy=y[m]
            rng=np.random.default_rng(20260305);repeat=rng.multinomial(k,np.ones(k)/k,size=2000)
            weights=np.vstack([np.ones(len(yy)),repeat[:,cluster]]);boot={}
            for mode in MODES:
                for stage in ('zero',*BRANCHES):
                    key=f'{mode}_{stage}';vals=[]
                    for seed in SEEDS:
                        v=f[f'{key}_{seed}'][m];vals.append(v)
                        z=weighted(yy,v,weights[:1])[0];record=r['per_seed'][mode][stage][str(seed)][subset]
                        assert np.allclose(z,[record['auroc'],record['average_precision']],atol=1e-12,rtol=0);checks+=1
                    p=np.mean(vals,axis=0);b=weighted(yy,p,weights);rec=r['average_probability'][mode][stage][subset]
                    assert np.allclose(b[0],[rec['auroc'],rec['average_precision']],atol=1e-12,rtol=0)
                    c=lock['thresholds'][key];threshold_record=rec['source_selected'];yes=p>=c
                    assert threshold_record['tp']==int(yy[yes].sum()) and threshold_record['fp']==int((1-yy[yes]).sum());checks+=1
                    boot[key]=b
            comparisons={}
            for label,(a,b) in pairs.items():
                z=boot[a]-boot[b];use=np.isfinite(z[1:]).all(axis=1)
                comparisons[label]=dict(eligible=int(use.sum()),observed=dict(zip(('auroc','ap'),z[0])),
                    interval95={key:np.percentile(z[1:,i][use],[2.5,97.5]).tolist() for i,key in enumerate(('auroc','ap'))})
            groups[subset]=dict(candidates=len(yy),ship=int(yy.sum()),explicit_nonship=int((yy==0).sum()),
                clusters=k,largest_cluster=int(max(counts)),singleton_clusters=int((counts==1).sum()),comparisons=comparisons)
    write(HERE/'spatial_uncertainty.json',dict(seed=20260305,replicates=2000,cluster_link_m=1000,
        conditional_on_two_observed_dates=True,manually_recalculated_rank_metric_and_ensemble_threshold_checks=checks,groups=groups))


if __name__=='__main__':main()
