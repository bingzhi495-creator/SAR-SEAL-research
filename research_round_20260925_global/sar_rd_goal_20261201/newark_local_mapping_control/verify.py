"""Verify raw retrieval by direct Spearman correlations and exact within-group address permutations."""
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
import numpy as np
from scipy.stats import spearmanr
from geometry import HERE,DATA,CPI,DAYS,READ
from retrieval import MASKS,LAYERS

def similarities(a,b,chosen,K):
    out=np.zeros((len(a),K))
    for i,arr in enumerate(a):
        first=i//K*K
        pool=np.column_stack([arr[chosen],b[first:first+K,chosen].T])
        out[i]=spearmanr(pool,axis=0).statistic[0,1:]
    return out

def randomization(s,K):
    perms=np.array(list(permutations(range(K))),dtype=np.int16)
    P=np.ones(1);scale=840
    chosen=np.isclose(s,s.max(axis=1,keepdims=True),atol=1.e-12,rtol=0)
    counts=chosen.sum(axis=1)
    credit=np.round(scale*chosen/counts[:,None]).astype(int)
    got=credit[np.arange(len(s)),np.arange(len(s))%K].sum()
    for start in range(0,len(s),K):
        block=credit[start:start+K]
        loc=block[np.arange(K)[None,:],perms].sum(axis=1)
        bins=np.bincount(loc)
        new=np.zeros(len(P)+len(bins)-1)
        for j in np.flatnonzero(bins):
            new[j:j+len(P)]+=P*bins[j]/len(perms)
        P=new
    assert abs(P.sum()-1)<1e-10 and abs((np.arange(len(P))/scale)@P-len(s)/K)<1e-9
    return dict(observed_fractional_firsts=float(got/scale),expected_random_hits=len(s)/K,
      exact_probability_at_least_observed_under_group_permutations=float(P[got:].sum()),
      conditional_null="Uniform bijection of focused and RD patch identities independently within each predeclared block of eight; nearby geography need not be exchangeable.",
      group_permutations=len(perms),groups=len(s)//K)

def validate():
    manifest=READ(HERE/"support.json");n=manifest["used"];K=manifest["K"]
    doc=READ(HERE/"retrieval.json")
    assert sha256((DATA/"paired.npz").read_bytes()).hexdigest()==manifest["private_blind_archive_sha256"]
    audits={};compared=0
    with np.load(DATA/"paired.npz") as z:
        for day in DAYS:
            audits[day]={}
            for cpi in CPI:
                for layer in LAYERS:
                    for view in ("full","center","outer"):
                        focus=z[f"{day}_{cpi}_focused"];rd=z[f"{day}_{cpi}_{layer}"]
                        sim=similarities(focus,rd,MASKS[view],K)
                        diag=sim[np.arange(n),np.arange(n)%K]
                        got=np.isclose(diag,sim.max(1),atol=1.e-12,rtol=0)/np.isclose(sim,sim.max(axis=1,keepdims=True),atol=1.e-12,rtol=0).sum(1)
                        expect=doc["cases"][day][str(cpi)][layer]["raw"][view]
                        assert abs(got.sum()-expect["top1_count"])<1e-10
                        assert abs(diag.mean()-expect["true_mean_similarity"])<1e-10
                        compared+=n*K
                        if cpi==64 and layer=="rd" and view=="full":audits[day]=randomization(sim,K)
    (HERE/"verification.json").write_text(json.dumps(dict(independently_scored_patch_pairs=compared,
        direct_Spearman_matches_reported_raw_retrieval=True,within_block_identity_null=audits),indent=2,allow_nan=False)+"\n",encoding="utf8")
if __name__=="__main__":validate()
