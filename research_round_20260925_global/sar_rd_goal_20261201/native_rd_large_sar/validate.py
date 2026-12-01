"""Independently replay the cut, confusion and rank statistics and paired late-object uncertainty."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DAYS = ("20200724","20200824","20200910")


def auc(y, score):
    n = int(y.sum())
    m = len(y)-n
    if not n or not m:
        return None
    return (rankdata(score)[y.astype(bool)].sum()-n*(n+1)/2)/(n*m)


def checked_cut(y, s):
    cuts = [np.nextafter(float(max(s)),np.inf), *sorted(set(s),reverse=True)]
    def correct(t):
        return np.mean(s[y==1]>=t) + np.mean(s[y==0]<t)
    return max(cuts, key=lambda t: (correct(t),t))


def run(cache, public):
    with np.load(cache/"native_rd_crop_classification/derived/cohort.npz") as z:
        y, day, sw = (z[k] for k in ("y","day","swath"))
    results = json.loads((public/"results.json").read_text())
    cuts = json.loads((public/"thresholds.json").read_text())
    path = cache/public.name
    if (path/"inputs.npz").is_file():
        with np.load(path/"inputs.npz") as z:keep=z["mask"]
    else:
        keep=np.ones(len(y),dtype=bool)
    y,day,sw=y[keep],day[keep],sw[keep]
    far = np.load(cache/"native_rd_crop_classification/derived/far.npy")[keep]
    mask = np.isin(day,DAYS)
    cal=np.isin(day,("20200706","20200719"))
    with np.load(path/"scores.npz") as z:
        scores={k:z[k].astype("f8") for k in z.files}
    checks=0
    for model, entries in results.items():
        s=scores[model]
        source_key=model.replace("focus_to_rd","focus_to_focus")
        for cut_name, input_scores in (("training_view_july",scores[source_key]),("testing_view_july",s)):
            assert checked_cut(y[cal],input_scores[cal]) == cuts[model][cut_name]
        for name, m in {"later":mask, "later_far":far, **{d: day==d for d in DAYS}}.items():
            core=entries[name]
            groups=[]
            for d in DAYS:
                for subswath in set(sw):
                    v=m&(day==d)&(sw==subswath)
                    a=auc(y[v],s[v])
                    if a is not None:groups.append((a,int(y[v].sum())*int((1-y[v]).sum())))
            actual=sum(v*n for v,n in groups)/sum(n for _,n in groups)
            assert abs(actual-core["within_date_swath"]["auc"])<1.e-12
            for label in ("training_view","testing_view"):
                q=core[label+"_cut"]
                pred=s[m]>=cuts[model][label+"_july"]
                truth=y[m]==1
                assert [q[k] for k in ("tp","fp","fn","tn")] == [
                    int((truth&pred).sum()),int((~truth&pred).sum()),int((truth&~pred).sum()),int((~truth&~pred).sum())]
                assert abs(auc(y[m],s[m])-q["auc"])<1.e-12
            checks+=1
    # Keep each late date and both class counts fixed; repeated nearby facilities can still be dependent.
    # Paired differences compare a single fixed pretrained encoder with both random alternatives.
    rng=np.random.default_rng(6042)
    bycl=[np.flatnonzero((day==d)&(y==label)) for d in DAYS for label in (0,1)]
    sampled=np.concatenate([rng.choice(v,size=(1500,len(v)),replace=True) for v in bycl],axis=1)
    paired={}
    for route in ("focus_to_focus","focus_to_rd","rd_to_rd"):
        single=scores["moco_"+route]
        controls=[scores[f"random_{seed}_"+route] for seed in (23,47,89)]
        ensemble=scores["random_mean_"+route]
        assert np.array_equal(ensemble,np.mean(controls,axis=0))
        def delta(ix):
            yy=y[ix]
            base=auc(yy,single[ix])
            return [base-np.mean([auc(yy,s[ix]) for s in controls]),base-auc(yy,ensemble[ix])]
        all_delta=delta(mask)
        limits=np.quantile(np.array([delta(row) for row in sampled]),[.025,.975],axis=0).T
        paired[route]={label:dict(observed=float(val),paired_bootstrap_95pct=bound.tolist())
                       for label,val,bound in zip(("moco_minus_average_individual_auc","moco_minus_ensemble_auc"),all_delta,limits)}
    out=dict(verified_model_scope_rows=checks,late_paired_resamples=1500,bootstrap_seed=6042,paired_differences=paired,
             scope="fixed published models and three dates, sampling within dates and class; ignores spatial dependence and is not a future-day uncertainty interval")
    (public/"validation.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--public",type=Path,default=HERE)
    a=parser.parse_args()
    run(a.cache,a.public)

