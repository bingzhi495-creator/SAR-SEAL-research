"""Independently reconstruct selected real four-view spectra and replay paired conditional ranks."""
from argparse import ArgumentParser
from pathlib import Path
from itertools import permutations
import numpy as np

from time_inputs import HERE,ROOT,put,read
from prepare import native_locations


def independent_spectra(raw):
    n=len(raw);cut=[int(n*j/4) for j in range(5)];p=[]
    for lo,hi in zip(cut,cut[1:]):
        v=raw[lo:hi].astype("c16");h=len(v)
        f=np.arange(-128,128)/256
        ou=np.exp(-2j*np.pi*f[:,None]*np.arange(h)[None,:])@v/np.sqrt(h)
        power=ou.real**2+ou.imag**2
        a=np.empty((64,64))
        for r in range(64):
            merged=power[r*4:(r+1)*4].mean(0)
            a[r]=np.add.reduceat(merged,np.arange(0,512,8))/8
        p.append(a)
    p=np.stack(p);den=p.mean()
    def transform(a):return (np.clip(10*np.log10(np.maximum(a/den,1e-12)),-24,24)/24).astype("f4")
    return transform(p),transform(np.mean(p,axis=0))


def main(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        y,day,sw,key=(z[k] for k in ("y","day","swath","key"))
    cache=data/HERE.name
    with np.load(cache/"views.npz") as f:
        assert np.array_equal(f["key"],key)
        v,av=f["ordered"],f["mean"]
        pp=f["permutation"]
    by=sorted(set(day))
    access=native_locations(ROOT,data);errors={};total=0
    for d in by:
        choices=[i for i in np.flatnonzero(day==d) if key[i] in access]
        if not choices:continue
        i=choices[0]
        native=np.load(access[key[i]],allow_pickle=False)
        a,b=independent_spectra(native)
        err=max(float(np.max(abs(a-v[i]))),float(np.max(abs(av[i]-b))))
        assert err<1.e-6
        errors[d]=err;total+=1
    assert total>=2 and set(map(tuple,pp))==set(permutations(range(4)))
    results=read(HERE/"results.json");cuts=read(HERE/"thresholds.json")
    with np.load(cache/"scores.npz") as f:scores={k:f[k].astype("f8") for k in f.files}
    late=day>="20200724";far=np.load(data/"native_rd_crop_classification/derived/far.npy")
    cal=np.isin(day,("20200706","20200719"));idx=np.where(late)[0]
    swath=np.array([d+"/"+w for d,w in zip(day,sw)])
    vals={};verified=0
    src=read(HERE.parent/"native_rd_bag_sar_transfer/thresholds.json")["cuts"]
    for k,s in scores.items():
        if k.startswith("zero_"):
            seed=k.split("_")[-1]
            expect=src["single_"+seed] if seed.isdigit() else src["single"]
        else:
            cand=[np.nextafter(s[cal].max(),np.inf),*sorted(set(s[cal]),reverse=True)]
            expect=max(cand,key=lambda t:(np.mean(s[cal&(y==1)]>=t)+np.mean(s[cal&(y==0)]<t),t))
        assert expect==cuts[k]
        group={**{d:day==d for d in by[-3:]},**{d+"_far":far&(day==d) for d in by[-3:]},"later":late,"later_far":far}
        for label,m in group.items():
            row=results[k][label];yes=y[m]==1;pred=s[m]>=expect
            pos=np.flatnonzero(m&(y==1));neg=np.flatnonzero(m&(y==0))
            p=s[pos,None]-s[neg];ok=swath[pos,None]==swath[neg]
            acc=((p>0)+.5*(p==0))
            def check(a,b):
                assert (a is None and b is None) or abs(a-b)<1.e-12
            check(float(acc.mean()) if acc.size else None,row["metrics"]["auc"])
            check(float(acc[ok].mean()) if ok.any() else None,row["stratified"]["auc_pair_weighted"])
            assert ok.sum()==row["stratified"]["within_pairs"]
            counts=[int((yes&pred).sum()),int((~yes&pred).sum()),int((yes&~pred).sum()),int((~yes&~pred).sum())]
            assert counts==[row["metrics"][j] for j in ("tp","fp","fn","tn")]
            verified+=1
    # Draw the same observations for every model; hold the three dates and swath/class counts fixed.
    rng=np.random.default_rng(4922)
    groups=[]
    for g in sorted(set(swath[late])):
        o=np.flatnonzero(late&(swath==g)&(y==1));n=np.flatnonzero(late&(swath==g)&(y==0))
        if len(o) and len(n):groups.append((rng.choice(o,(2000,len(o))),rng.choice(n,(2000,len(n)))))
    def resamples(s):
        credit=0.;den=0
        for o,n in groups:
            diff=s[o][:,:,None]-s[n][:,None,:]
            credit+=((diff>0)+.5*(diff==0)).sum((1,2));den+=o.shape[1]*n.shape[1]
        assert den==672
        return credit/den
    for init in ("random","focused","zero"):
        new=init+"_ordered"
        for other in ("permuted","mean_repeated"):
            compare=init+"_"+other
            a=resamples(scores[new])-resamples(scores[compare])
            obs=results[new]["later"]["stratified"]["auc_pair_weighted"]-results[compare]["later"]["stratified"]["auc_pair_weighted"]
            vals[new+"_minus_"+other]=dict(observed=obs,conditional_95pct=np.quantile(a,[.025,.975]).tolist())
    perm_err={s:float(abs(scores["zero_ordered_"+s]-scores["zero_permuted_"+s]).max()) for s in ("23","47","89")}
    assert max(perm_err.values())<1.e-5
    put(HERE/"verification.json",dict(independent_direct_dft_agreement_by_date=errors,verified_threshold_scope_combinations=verified,
        actual_unique_fixed_orders=len(set(map(tuple,pp))),zero_step_exchangeability_max_score_difference=perm_err,
        paired_date_swath_class_resamples=2000,conditional_auc_differences=vals))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__);parser.add_argument("data",type=Path)
    main(parser.parse_args().data)

