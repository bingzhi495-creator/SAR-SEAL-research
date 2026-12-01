"""Fit a frozen-feature ship-identity classifier and replay the exact registered candidate pools."""
import argparse
from collections import Counter,defaultdict
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import log_expit
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('SAR_RD_RESEARCH_ROOT',HERE.parent))
sys.path.insert(0,str(HERE.parent/'identity_exposure_audit'))
import audit
from audit import EARLY,LATER,SEEDS,get,geometry,schedule
from dense import CenterModel
sys.path.insert(0,str(HERE.parent/'dense_identity_heads'))
import evaluate_heads

ARMS=('all','shuffled','seen_only','power')
OLD=HERE.parent/'dense_identity_heads'


def put(name,info):
    (HERE/name).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n',encoding='utf8')


def load_models(data):
    """Only use released ordinary development weights, never update backbone parameters."""
    out=[]
    for seed in SEEDS:
        model=CenterModel()
        model.net[0]=nn.Conv2d(2,12,3,padding=1)
        state=torch.load(data/'dense_polar_channels'/f'aligned_{seed}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state)
        model.requires_grad_(False).eval()
        out.append(model)
    return out


def features(day,data,nets):
    cached=data/HERE.name
    early=day in EARLY
    if early: rows,centers,_=geometry(day,data)
    else: rows=geometry(day,data);centers=None
    rows=[r for r in rows if r['role'] in ('ship','nonship') and
          (r['valid_loss'] if early else r['region'] in ('isolated','remainder'))]
    points=[(r['row'],r['col']) for r in rows]
    pools={}
    for scope in (('full',) if early else ('full','sub')):
        suffix='' if scope=='full' else '_sub'
        with np.load(data/OLD.name/(day+suffix+'_calls.npz')) as f:pools[scope]=f['ordinary']
        a=pools[scope][:,1:].astype(int)
        assert np.array_equal(a,pools[scope][:,1:]) and len(np.unique(a,axis=0))==len(a)
        points.extend(map(tuple,a))
    coords=sorted(set(points))
    index={p:i for i,p in enumerate(coords)}
    groups=defaultdict(list)
    for i,(r,c) in enumerate(coords):groups[audit.adapt.tile_name(r,c)].append(i)
    sites=np.array(coords)
    vec=np.full((len(coords),26),np.nan,dtype='f4')
    logit=np.full(len(coords),np.nan,dtype='f4')
    src=data/'dense_polar_channels'/day
    for name,ii in groups.items():
        with np.load(src/name) as z,torch.inference_mode():
            ro,co=z['offset']
            y,x=(sites[ii]-[ro,co]).T
            domain=z['domain']
            assert domain[y,x].all()
            raw=torch.from_numpy(np.stack([z['vh'],z['vv']])[None])
            mask=torch.from_numpy(domain[None,None]).to(dtype=raw.dtype)
            hs=[net.net[:-1](raw) for net in nets]
            logits=[net.net[-1](h) for net,h in zip(nets,hs)]
            logit[ii]=torch.stack(logits).mean(0)[0,0,y,x].numpy()
            value=torch.cat([*hs,raw],dim=1)
            weights=F.avg_pool2d(mask,3,1,1)
            means=F.avg_pool2d(value*mask,3,1,1)[0,:,y,x]/weights[0,:,y,x]
            vec[ii]=means.T.numpy()
    assert np.isfinite(vec).all() and np.isfinite(logit).all()
    iy=np.array([index[(p['row'],p['col'])] for p in rows],int)
    out=dict(refs=vec[iy],role=np.array([r['role']=='ship' for r in rows]),
        isolated=np.array([r['region']=='isolated' for r in rows]),window=np.array([r['window'] if early else -1 for r in rows]))
    if early:out['centers']=centers
    difference=0.
    for scope,a in pools.items():
        inds=np.array([index[tuple(p)] for p in a[:,1:].astype(int)])
        delta=float(np.max(np.abs(logit[inds]-a[:,0])))
        assert delta<1e-4,(day,scope,delta)
        difference=max(difference,delta)
        out[scope+'_features']=vec[inds]
    np.savez_compressed(cached/(day+'_features.npz'),**out)
    info=get(OLD/f'scan_{day}.json')
    put(f'scan_{day}.json',dict(cells=info['cells'],area_km2=info['area_km2'],
        isolated_cells=info['isolated_cells'],isolated_area_km2=info['isolated_area_km2'],
        fixed_candidates={s:len(a) for s,a in pools.items()},reference_events=len(rows),
        maximum_absolute_frozen_detector_logit_error=difference,feature_dimensions=26))
    print(day,dict(confirmed=len(rows),pools={s:len(v) for s,v in pools.items()},base_diff=difference),flush=True)


def fit(data):
    cache=data/HERE.name
    groups=[];targets=[];counts=[];windows=[];days=[]
    for d in EARLY:
        with np.load(cache/(d+'_features.npz')) as a:
            groups.append(a['refs'].astype('f8')); targets.append(a['role']);counts.append(a['centers']);windows.append(a['window'])
            days.extend([d]*len(targets[-1]))
    assert [(int(y.sum()),int((~y).sum())) for y in targets]==[(78,94),(75,70)]
    x=np.vstack(groups)
    mean=x.mean(0);sd=x.std(0);sd[sd==0]=1
    z=(x-mean)/sd
    dates=np.array(days);truth=np.concatenate(targets).astype(int)
    shuffled=truth.copy()
    rng=np.random.default_rng(np.random.SeedSequence([20261202,486]))
    for d in EARLY:shuffled[dates==d]=rng.permutation(truth[dates==d])
    present=set()
    for seed in SEEDS:
        order,_=schedule(counts,seed)
        present.update(order.ravel().tolist())
    indices=np.concatenate([w+sum(map(len,counts[:i])) for i,w in enumerate(windows)])
    seen=np.isin(indices,list(present))
    assert seen.sum()==215 and truth[seen].sum()==128
    saved=dict(mean=mean,sd=sd)
    details={}
    for arm in ARMS:
        keep=seen if arm=='seen_only' else np.ones(len(z),bool)
        y=(shuffled if arm=='shuffled' else truth)[keep]
        features=z[keep,24:] if arm=='power' else z[keep,:24]
        day=dates[keep]
        weights=np.zeros(len(y));strata={}
        for d in EARLY:
            strata[d]={}
            for value,key in [(0,'nonship'),(1,'ship')]:
                sel=(day==d)&(y==value)
                weights[sel]=317/(4*sel.sum())
                strata[d][key]=int(sel.sum())
        assert abs(weights.sum()-317)<1e-9 and np.all(weights>0)
        clf=LogisticRegression(C=1,penalty='l2',solver='lbfgs',tol=1e-8,max_iter=1000)
        clf.fit(features,y,sample_weight=weights)
        assert max(clf.n_iter_)<1000
        saved[arm+'_coef']=clf.coef_[0];saved[arm+'_b']=clf.intercept_
        details[arm]=dict(training_events=len(y),strata=strata,weighted_mass=317,dimensions=features.shape[1],
                          lbfgs_steps=int(clf.n_iter_[0]),uniform_within_each_date_class=True,
                          changed_labels=int(np.sum(y!=truth[keep])))
    np.savez(cache/'linear.npz',**saved)
    put('training.json',dict(arms=details,unlabelled_scaler_rows=len(x),source_features_frozen=True,
        both_original_seeds_used_as_features=SEEDS,shape=[len(x),x.shape[1]],l2_inverse_regularization=1,
        included_all_training_nonships=164,included_20200724_training_nonships=70))


def identity(x,q):
    scaled=(x.astype('f8')-q['mean'])/q['sd']
    return {k:(scaled[:,24:] if k=='power' else scaled[:,:24])@q[k+'_coef']+q[k+'_b'][0] for k in ARMS}


def score_calls(day,data):
    cache=data/HERE.name
    with np.load(cache/(day+'_features.npz')) as ar,np.load(cache/'linear.npz') as q:
        for name in (('full',) if day in EARLY else ('full','sub')):
            suff='' if name=='full' else '_sub'
            with np.load(data/OLD.name/(day+suff+'_calls.npz')) as old:
                ordinary=old['ordinary']
            assert np.all(ordinary[:-1,0]>=ordinary[1:,0])
            values={'ordinary':ordinary}
            for key,score in identity(ar[name+'_features'],q).items():
                fused=log_expit(ordinary[:,0])+log_expit(score)
                arr=np.column_stack((fused,ordinary[:,1:]))
                ix=np.argsort(-fused,kind='stable')
                values[key]=arr[ix]
                assert np.array_equal(values[key][np.argsort(ix),1:],ordinary[:,1:])
            np.savez_compressed(cache/f'{day}{suff}_calls.npz',**values)


def conditional(data):
    cache=data/HERE.name
    collected=defaultdict(list)
    with np.load(cache/'linear.npz') as q:
        for day in LATER:
            with np.load(cache/f'{day}_features.npz') as inp:
                masks={'full_supported':np.ones(len(inp['role']),bool),'external_supported':inp['isolated']}
                for name,score in identity(inp['refs'],q).items():
                    for scope,m in masks.items():
                        vals=list(zip(inp['role'][m],score[m]))
                        collected[day,scope,name]=vals
                        collected['pooled',scope,name].extend(vals)
    out=defaultdict(lambda:defaultdict(dict))
    for (day,scope,key),pairs in collected.items():
        truth,score=zip(*pairs)
        out[day][scope][key]=dict(ships=int(sum(truth)),nonships=len(truth)-sum(map(int,truth)),
            auroc=float(roc_auc_score(truth,score)) if len(set(truth))>1 else None,
            ap=float(average_precision_score(truth,score)) if len(set(truth))>1 else None,
            constant_score_ap=float(np.mean(truth)))
    put('conditional.json',out)


def main(mode,data):
    cache=data/HERE.name
    cache.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    evaluate_heads.HERE=HERE
    if mode=='july':
        nets=load_models(data)
        for day in EARLY:features(day,data,nets)
        fit(data)
        for day in EARLY:score_calls(day,data)
        evaluate_heads.calibrate(data)
    elif mode=='later':
        assert get(HERE/'thresholds.json')['ships']==88
        lock=hashlib.sha256((HERE/'thresholds.json').read_bytes()).digest()
        nets=load_models(data)
        for day in LATER:
            features(day,data,nets)
            score_calls(day,data)
        evaluate_heads.evaluate(data)
        conditional(data)
        assert hashlib.sha256((HERE/'thresholds.json').read_bytes()).digest()==lock


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['july','later'])
    parser.add_argument('data',type=Path)
    arg=parser.parse_args()
    main(arg.stage,arg.data)
