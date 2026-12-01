"""Check aggregate feature and residual identities with per-chip sorted pixels and augmented least squares."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from compare import HERE,ACTIVE,base,original,datasets,fit_ridge,profiles


def scalar_features(x,width):
    rows=[]
    for j in range(13):
        start,stop=(4*j,4*j+16) if width==16 else (max(0,4*j-7),min(64,4*j+23))
        ordered=np.sort(x[:,start:stop].ravel().astype("f8"))
        def quantile(prob):
            where=prob*(len(ordered)-1)
            i=int(where)
            return ordered[i]+(where-i)*(ordered[min(i+1,len(ordered)-1)]-ordered[i])
        rows.append([sum(ordered)/len(ordered),np.sqrt(np.mean((ordered-ordered.mean())**2)),
                     quantile(.1),quantile(.9),ordered[-1]])
    return np.asarray(rows)


def augmented(x,y):
    x=x.reshape(-1,x.shape[-1]);y=y.reshape(-1,y.shape[-1])
    penalty=np.sqrt(.1*len(x))*np.eye(x.shape[1])
    return np.linalg.lstsq(np.r_[x,penalty],np.r_[y,np.zeros((len(penalty),y.shape[1]))],rcond=None)[0]


def run(project,data,external):
    keys,td,ts,es,er=base.early(data)
    wrong,_=base.derange(td,ts)
    domain=datasets(project,data,external)
    old=json.loads((HERE/("external.json" if external else "historical.json")).read_bytes())["result"]
    error=0.;matrixerr=0.;measureerr=0.;verified=0
    coef={}
    nets=base.load_weights(data/"native_rd_empty_training","empty")
    for seed,net in zip(original.SEEDS,nets):
        with np.load(data/base.HERE.name/f"seed_{seed}.npz") as state:
            target=(base.features(es,net)-state["mu_s"])/state["sd_s"]
        for width in (16,30):
            x=profiles(er,width)
            every=np.linspace(0,len(x)-1,11,dtype=int)
            for i in every:
                error=max(error,float(abs(scalar_features(er[i],width)-x[i]).max()))
            xx,mean,sd=base.normalize(x)
            for name,y in (("",target),("_wrong",target[wrong])):
                coef[seed,width,name]=augmented(xx,y)
                matrixerr=max(matrixerr,float(np.max(abs(coef[seed,width,name]-fit_ridge(xx,y)))))
            for split,(date,sw,s,r) in domain.items():
                hf=base.features(s,net)
                with np.load(data/base.HERE.name/f"seed_{seed}.npz") as state:
                    hf=(hf-state["mu_s"])/state["sd_s"]
                held_stats=np.array([scalar_features(row,width) for row in r])
                for name in ("","_wrong"):
                    pred=((held_stats-mean)/sd)@coef[seed,width,name]
                    for day in np.unique(date):
                        sel=date==day;g=sw[sel];p=pred[sel];f=hf[sel]
                        # The two-way residual is y - chart mean - band-by-swath
                        # mean + sub-swath grand mean.
                        def residual(a):
                            out=a.copy()
                            for key in np.unique(g):
                                ix=g==key;b=a[ix]
                                out[ix]=b-b.mean(1,keepdims=True)-b.mean(0,keepdims=True)+b.mean((0,1),keepdims=True)
                            return out
                        pp,ff=residual(p),residual(f)
                        for label,idx in ACTIVE.items():
                            a=pp[:,idx];b=ff[:,idx]
                            mse=float(((a-b)**2).mean())
                            targ=float((b*b).mean())
                            saved=old[split]["values"][str(seed)][day][f"brightness{width}{name}"]["date_swath_edge_removed"][label]
                            measureerr=max(measureerr,abs(saved["correct_mse"]-mse),abs(saved["zero_prediction_mse"]-targ))
                            verified+=1
    assert error<1.e-12 and matrixerr<1.e-10 and measureerr<1.e-10
    base.write(HERE/("verify_external.json" if external else "verify_historical.json"),dict(
        independent_early_sorted_pixel_summary_max_abs=error,independent_augmented_ridge_max_abs=matrixerr,
        independent_two_way_residual_mse_max_abs=measureerr,checked_seed_day_arm_band_metrics=verified,
        predictors_trained_only_on_early_charts=len(keys)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    p.add_argument("--external",action="store_true");a=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        run(a.project,a.data,a.external)
