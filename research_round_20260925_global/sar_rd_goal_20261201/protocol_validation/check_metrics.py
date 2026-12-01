"""Audit event-matching precision and exact intervals using synthetic counts and synthetic local-metre positions."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, binom, binomtest, chi2, poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from score_ground import mark_scene, metrics


def binomial_limits(successes, trials, confidence=.95):
    """Conditional proportion, exact two-sided equal-tail interval, and independent one-sided lower limit."""
    if not isinstance(successes, int) or not isinstance(trials, int) or not 0 <= successes <= trials:
        raise ValueError("Binomial counts must be nonnegative integers with successes <= trials")
    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence")
    if trials == 0:
        return dict(point=None, interval=None, lower_one_sided=None)
    alpha = 1-confidence
    def lower(tail):
        return 0. if successes==0 else float(beta.ppf(tail, successes, trials-successes+1))
    upper = 1. if successes==trials else float(beta.isf(alpha/2, successes+1, trials-successes))
    return dict(point=successes/trials, interval=[lower(alpha/2),upper], lower_one_sided=lower(alpha))


def density_limits(count, area_km2, confidence=.95):
    """Point false alerts and exact one-sided upper limit per 1000 square km of searchable water."""
    if not isinstance(count,int) or count<0 or not 0<confidence<1:
        raise ValueError("Invalid count or confidence")
    if not math.isfinite(area_km2) or area_km2<=0:
        raise ValueError("A positive, finite observation area in square km is required")
    upper_count = .5*chi2.ppf(confidence,2*(count+1))
    return dict(point=count*1000/area_km2, upper_one_sided=float(upper_count)*1000/area_km2)


def check_intervals():
    largest_binomial_error = 0.
    bins = 0
    for n in (1,2,5,15,50,200):
        for k in range(n+1):
            stats = binomial_limits(k,n)
            low,high = stats["interval"]
            exact = binomtest(k,n).proportion_ci(method="exact", confidence_level=.95)
            diff = [abs(exact.low-low),abs(exact.high-high)]
            if k>0:
                lo = brentq(lambda p:binom.sf(k-1,n,p)-.05,0,1)
                diff.append(abs(lo-stats["lower_one_sided"]))
            largest_binomial_error=max(largest_binomial_error,*diff)
            bins+=1
    assert largest_binomial_error<1.e-9 and binomial_limits(0,0)["point"] is None
    assert binomial_limits(0,10)["interval"][0]==0 and binomial_limits(10,10)["interval"][1]==1
    largest_poisson_error=0.
    counts=[0,1,2,3,5,10,50,100,1000]
    for k in counts:
        upper = density_limits(k,1000)["upper_one_sided"]
        inverted = brentq(lambda rate:poisson.cdf(k,rate)-.05,0,4*(k+10))
        largest_poisson_error=max(largest_poisson_error,abs(upper-inverted))
    assert largest_poisson_error<1.e-9
    minimum_area=-1000*math.log(.05)
    assert density_limits(0,1000)["upper_one_sided"]>1
    assert abs(density_limits(0,minimum_area)["upper_one_sided"]-1)<1.e-12
    assert density_limits(0,2995)["upper_one_sided"]>1 and density_limits(0,2996)["upper_one_sided"]<1
    return dict(binomial_cases=bins,binomial_max_absolute_difference=largest_binomial_error,
                poisson_counts=counts,poisson_max_absolute_difference=largest_poisson_error,
                zero_fp_area_for_upper_one=minimum_area)


def synthetic_association():
    def pos(x):
        return np.array([float(x),0.,0.])
    refs=[("ship",pos(0)),("ship",pos(1000)),("ship",pos(2000)),("nonship",pos(5000)),("uncertain",pos(8000))]
    calls=[(.99,pos(0),"a"),(.98,pos(75),"b"),(.97,pos(150),"a"),(.96,pos(1200),"a"),
           (.95,pos(5000),"a"),(.94,pos(8000),"a"),(.93,pos(11000),"a")]
    marks, merged=mark_scene(refs,calls)
    expected=["tp","duplicate","tp","explicit_nonship","ignored","unmatched"]
    assert merged==1 and [k for _,k in marks]==expected
    matched=metrics(Counter(k for _,k in marks),3,1000.,.93)
    assert (matched["tp"],matched["fp"],matched["fn"])==(2,3,1)
    assert (matched["precision"],matched["recall"],matched["fp_per_1000_km2"])==(2/5,2/3,3)
    # A higher-scored cross-chip response suppresses its neighbour; two responses 75.01 m apart both survive.
    edge,_=mark_scene([("ship",pos(0))],[(.99,pos(0),"a"),(.98,pos(75.01),"b"),(.97,pos(200.01),"b")])
    assert [k for _,k in edge]==["tp","duplicate","unmatched"]
    assert metrics(Counter(),0,1000.,.93)["precision"] is None
    return dict(merged=merged,counts=matched,precision=binomial_limits(2,5),recall=binomial_limits(2,3))


if __name__=="__main__":
    result=dict(data="synthetic examples; no acquisition data input",association=synthetic_association(),
                exact_inversion_checks=check_intervals(), illustrative_density_0_in_1000=density_limits(0,1000),
                illustrative_density_1_in_1000=density_limits(1,1000), illustrative_precision_9_of_10=binomial_limits(9,10))
    (HERE/"synthetic_checks.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result["exact_inversion_checks"]))
