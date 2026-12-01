"""Train linear within-chart preference heads and replay unchanged historical sea candidates."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_band_alignment"))
import alignment as model

SEEDS=(23,47,89)
READOUT=dict(paired=("paired","source_all"),direct=("source","source_all"),
             wrong_chart=("wrong_chart","source_all"),rd_supervised=("target","target_all"),
             named_only=("paired","source_named"),unregistered_only=("paired","source_unregistered"),
             random_preference=("paired","source_random"),rd_random=("target","target_random"))
OLD="original_per_band"


def examples(labels):
    triples=[]
    kind=[]
    weight=[]
    for code in (1,0):
        eligible=np.flatnonzero((labels==code).any(1)&(labels==2).any(1))
        for j in eligible:
            p=np.flatnonzero(labels[j]==2); n=np.flatnonzero(labels[j]==code)
            for a in p:
                for b in n:
                    triples.append((j,a,b)); kind.append(code)
                    weight.append(len(labels)/2/len(eligible)/len(p)/len(n))
    ii=np.asarray(triples)
    kind=np.asarray(kind); w=np.array(weight)
    for c,nchart,npair in ((1,26,213),(0,343,10331)):
        use=kind==c; charts=np.unique(ii[use,0])
        assert len(charts)==nchart and use.sum()==npair
        mass=np.bincount(ii[use,0],w[use],minlength=len(labels))[charts]
        assert np.allclose(mass,len(labels)/2/nchart,rtol=1e-14)
    return ii,kind,w


def directions(ii,kind,days,seed):
    rng=np.random.default_rng([20261202,seed])
    sign=np.ones(len(ii))
    for c in (1,0):
        for day in model.HISTORY:
            possible=np.unique(ii[(kind==c)&(days[ii[:,0]]==day),0])
            # Randomize which side of one-half an odd-sized stratum receives.
            count=len(possible)//2+int((len(possible)%2) and rng.integers(2))
            swap=rng.permutation(possible)[:count]
            sign[(kind==c)&np.isin(ii[:,0],swap)]=-1
    return sign


def fit_linear(x,weights,sign):
    centered=x*sign[:,None]
    a=np.r_[centered,-centered]
    y=np.r_[np.ones(len(x),int),np.zeros(len(x),int)]
    w=np.tile(weights*.5,2)
    assert np.isclose(w.sum(),471) and np.isclose(w[y==1].sum(),w[y==0].sum())
    net=LogisticRegression(fit_intercept=False,C=1.,tol=1e-8,max_iter=1500,solver="lbfgs")
    net.fit(a,y,sample_weight=w)
    coef=net.coef_[0]
    # Gradient for the unduplicated pairwise objective and explicit unit L2.
    residual=coef-centered.T@(weights*expit(-centered@coef))
    assert net.n_iter_[0]<1500 and max(abs(residual))<1.e-3
    return coef,dict(iterations=int(net.n_iter_[0]),gradient_max_abs=float(max(abs(residual))))


def fraction(diff,w):
    return float(np.average((diff>0)+.5*(diff==0),weights=w))


def fit(project,data):
    keys,days,_,source,rd=model.early(data)
    assert len(keys)==471 and len(set(keys))==471
    labels,_=model.band_classes(keys,project)
    ii,kind,w=examples(labels)
    root=data/HERE.name;root.mkdir(exist_ok=True)
    fitted={}
    for seed,net in zip(SEEDS,model.load_weights(data/"native_rd_empty_training","empty")):
        wrong=directions(ii,kind,days,seed)
        with np.load(data/model.HERE.name/f"seed_{seed}.npz") as z:
            state={k:z[k] for k in z.files}
        feature={}
        for dom,inputs,direction in (("source",source,"source"),("target",rd,"target")):
            raw=model.features(inputs,net)
            v=model.projection(raw,state,direction)
            assert abs(v.mean((0,1))).max()<1.e-8
            feature[dom]=v[ii[:,0],ii[:,1]]-v[ii[:,0],ii[:,2]]
        params={};statistics={}
        for name in sorted(set(head for _,head in READOUT.values())):
            domain,option=name.split("_")
            use=(kind==1) if option=="named" else (kind==0) if option=="unregistered" else np.ones(len(kind),bool)
            chosen=w[use]*len(keys)/w[use].sum()
            orientation=wrong[use] if option=="random" else np.ones(use.sum())
            coef,record=fit_linear(feature[domain][use],chosen,orientation)
            params[name]=coef
            true_score=feature[domain]@coef
            for c,label in ((1,"named"),(0,"unregistered")):
                has=kind==c
                record[label+"_in_sample_original_preference"]=fraction(true_score[has],w[has])
            statistics[name]=record
        np.savez_compressed(root/f"head_{seed}.npz",**params)
        by_type={}
        for c,label in ((1,"named"),(0,"unregistered")):
            flip=(kind==c)&(wrong<0)
            by_type[label]=dict(reversed_charts=len(np.unique(ii[flip,0])),reversed_pairs=int(flip.sum()))
        fitted[str(seed)]=dict(heads=statistics,random_preference_reversals=by_type)
    groups={}
    for d in model.HISTORY:
        daysel=days[ii[:,0]]==d
        groups[d]={str(c):dict(charts=len(np.unique(ii[daysel&(kind==c),0])),pairs=int(np.sum(daysel&(kind==c)))) for c in (1,0)}
    named=set(ii[kind==1,0]);unreg=set(ii[kind==0,0])
    model.write(HERE/"training.json",dict(early_dates=list(model.HISTORY),input_charts=len(keys),
        real_comparison_charts_union=len(named|unreg),charts_in_both_categories=len(named&unreg),
        available_training_charts_without_any_pair=len(keys)-len(named|unreg),bands_per_chart=13,
        measured_pairs_by_class={"named":213,"unregistered":10331},by_day=groups,
        category_loss_masses=[float(w[kind==c].sum()) for c in (1,0)],fits=fitted))


def charts(project,data):
    root=data/HERE.name
    nets=model.load_weights(data/"native_rd_empty_training","empty")
    for d in model.DAYS:
        with np.load(data/"native_rd_candidate_band"/f"{d}_bands.npz") as b:
            ids,valid=b["ids"],b["valid"]
        paths={int(f.name.split("-VD_")[1].split("_")[0]):f for f in (model.folder(project,d)/"native").glob("*-vh-*-VD_*_rescaled.npy")}
        x=np.stack([model.rd_view(np.load(paths[k],mmap_mode="r",allow_pickle=False))[0] for k in ids[valid]])
        scores={name:[] for name in READOUT}
        for seed,net in zip(SEEDS,nets):
            raw=model.features(x,net)
            with np.load(data/model.HERE.name/f"seed_{seed}.npz") as st,np.load(root/f"head_{seed}.npz") as heads:
                projected={direction:model.projection(raw,st,direction) for direction,_ in set(READOUT.values())}
                for arm,(direction,head) in READOUT.items():
                    scores[arm].append(expit(projected[direction]@heads[head]))
        result={}
        for arm,s in scores.items():
            mat=np.full((len(ids),13),np.nan)
            mat[valid]=logit(np.clip(np.mean(s,axis=0),1.e-12,1-1.e-12))
            result[arm]=mat
        with np.load(data/model.HERE.name/f"{d}_scores.npz") as old:
            result[OLD]=old["paired"]
            assert np.array_equal(np.isfinite(result[OLD]),np.isfinite(result["paired"]))
        np.savez_compressed(root/f"{d}_scores.npz",**result)


def replay(project,data,stage):
    import sea
    # The original reader takes cache name and method list from its module. Change
    # those two inputs only inside this isolated process.
    sea.HERE,sea.ARMS=HERE,tuple(READOUT)+(OLD,)
    sea.replay.run_experiment(project,data,stage,HERE,sea.read_scores,(("base","base"),),
                              "paired",("base",OLD,"paired_shuffled","random_preference"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","charts","calibrate","evaluate"))
    p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if a.stage=="fit":
            fit(a.project,a.data)
        elif a.stage=="charts":
            charts(a.project,a.data)
        else:
            replay(a.project,a.data,a.stage)
