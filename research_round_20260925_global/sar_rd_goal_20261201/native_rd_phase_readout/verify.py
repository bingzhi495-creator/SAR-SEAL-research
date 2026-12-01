"""Verify splits, transformed impulses, discrete ranking counts and fixed-stratum sampling sensitivity."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare import ARMS,fit
from features import HERE,PRIOR,analyze,save,transform


def wins(y,s):
    p=s[y==1];neg=np.sort(s[y==0])
    return (np.searchsorted(neg,p,"left")+np.searchsorted(neg,p,"right")).sum()/2,len(p)*len(neg)


def bootstrap(y,day,sw,scores,keep):
    # Keep stratum sizes and the acquisition dates fixed. Rows, not individual positive-negative pairs, are sampled.
    rng=np.random.default_rng([20261204,826])
    rep=2000
    by=np.zeros((len(ARMS),rep));total=0
    for d in sorted(set(day[keep])):
        for w in sorted(set(sw[keep])):
            g=keep&(day==d)&(sw==w)
            left=np.flatnonzero(g&(y==1));right=np.flatnonzero(g&(y==0))
            if not len(left) or not len(right):
                continue
            ids=rng.choice(left,(rep,len(left)));jds=rng.choice(right,(rep,len(right)))
            total+=len(left)*len(right)
            for i,arm in enumerate(ARMS):
                dif=scores[arm][ids][:,:,None]-scores[arm][jds][:,None,:]
                by[i]+=(dif>0).sum((1,2))+.5*(dif==0).sum((1,2))
    by/=total
    return {k:np.quantile(x,[.025,.5,.975]).tolist() for k,x in (
        ("observed_minus_zero",by[0]-by[2]),("observed_minus_random",by[0]-by[1]))}


def verify(data):
    n,t=129,11;signal=np.zeros((n,512),complex)
    signal[t,:]=np.linspace(1.,2.,512)*np.exp(1.13j)
    _,cross,_,_=analyze(transform(signal))
    err=float(abs(cross-np.exp(-2j*np.pi*t/n)).max())
    assert err<1e-12
    results=json.loads((HERE/"results.json").read_bytes())["models"]
    old=data/PRIOR.name/"derived"
    with np.load(old/"cohort.npz") as z,np.load(data/HERE.name/"scores.npz") as ss,np.load(old/"scores.npz") as old_scores:
        day=z["day"];sw=z["swath"];y=z["y"]
        tr,cal,test,far=fit.partitions(z)
        assert np.array_equal(far,np.load(old/"far.npy"))
        assert [sum(tr),sum(cal),sum(test),sum(far)]==[298,79,154,83]
        assert np.array_equal(ss["zero"],old_scores["true"])
        assert all(np.array_equal(ss[f"zero_{seed}"],old_scores[f"true_{seed}"]) for seed in fit.SEEDS)
        matched={}
        for name in ss:
            s=ss[name];q=results[name];cut=q["cut"]
            thresholds=np.r_[np.nextafter(float(s[cal].max()),np.inf),np.unique(s[cal])[::-1]]
            merit=[(s[cal&(y==1)]>=v).mean()+(s[cal&(y==0)]<v).mean() for v in thresholds]
            assert cut==thresholds[np.argmax(merit)]
            for series,m in (("later",test),("later_far",far)):
                v=q["groups"][series];hits=(s>=cut)
                assert (v["tp"],v["fp"],v["fn"],v["tn"])==tuple(np.sum(m&(y==label)&(hits==flag)) for label,flag in ((1,1),(0,1),(1,0),(0,0)))
                a,b=wins(y[m],s[m]);assert a/b==v["auc"] or abs(a/b-v["auc"])<1e-14
                nums=[]
                for d in set(day[m]):
                    for w in set(sw[m]):
                        sel=m&(day==d)&(sw==w)
                        nums.append(wins(y[sel],s[sel]))
                left,right=np.sum(nums,axis=0)
                assert abs(left/right-q["within_date_swath"][series]["weighted_auc"])<1e-14
                if series=="later" and name in ARMS:matched[name]=dict(credit=float(left),comparable_pairs=int(right))
        uncertainty={name:bootstrap(y,day,sw,ss,m) for name,m in (("later",test),("later_far",far))}
    save(HERE/"verification.json",dict(analytic_single_pulse_complex_cross_max_error=err,
         phase_free_scores_exact_all_samples_three_seeds=True,threshold_confusion_and_strata_rechecked=len(results),
         within_day_swath_auc_pair_credits=matched,conditional_stratified_bootstrap=uncertainty,
         interpretation="Post hoc sensitivity: 2000 resamples of whole events within fixed date, swath and class; original stratum sizes, calibrated thresholds and fitted models fixed. Not a confidence interval over new dates."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);verify(p.parse_args().data)
