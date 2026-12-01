"""Score static-ground reconstruction while preserving range structure in azimuth nulls."""
import json
from pathlib import Path
import warnings

import numpy as np

ROOT=Path(__file__).resolve().parent


def log_residual(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        vals=np.log(np.where(a>0,a,np.nan))
        return vals-np.nanmedian(vals,axis=0,keepdims=True)


def corr(x,y):
    mask=np.isfinite(x)&np.isfinite(y)
    return float(np.corrcoef(x[mask],y[mask])[0,1])


def partition(ref,image,opposite,selected,rng):
    x,y,wrong=ref[:,selected],image[:,selected],opposite[:,selected]
    shift_checks={}
    for s in (-4,-2,-1,1,2,4):
        xa,ya=(x[s:],y[:-s]) if s>0 else (x[:s],y[-s:])
        shift_checks[str(s)]=corr(xa,ya)
    true=corr(x,y)
    null=[]
    shuffled=y.copy()
    valid=[np.flatnonzero(np.isfinite(x[:,j])&np.isfinite(y[:,j])) for j in range(x.shape[1])]
    for _ in range(200):
        for j,idx in enumerate(valid):
            shuffled[idx,j]=rng.permutation(y[idx,j])
        null.append(corr(x,shuffled))
    quantile=float(np.quantile(null,.99))
    return dict(evaluable_cells=int(np.isfinite(x*y).sum()),range_columns=int(selected.sum()),
         physical_phase_r=true,reverse_phase_r=corr(x,wrong),null_median=float(np.median(null)),
         null_p99=quantile,randomization_p_one_sided=(sum(v>=true for v in null)+1)/201,
         azimuth_offset_grid_cell_correlations=shift_checks,
         predeclared_2d_check_passed=bool(true>=.20 and true>quantile))


def main():
    data=np.load(ROOT/"private"/"land_images.npz")
    x,y,wrong=[log_residual(data[k]) for k in ("reference","positive_phase","negative_phase")]
    cols=np.arange(x.shape[1])
    result={}
    rng=np.random.default_rng(20261201)
    for name,fold in (("development",0),("held_out",1)):
        selected=(cols//16)%2==fold
        result[name]=partition(x,y,wrong,selected,rng)
    payload=dict(metric="Pearson log intensity after subtracting each range-column median independently",
                 seed=20261201,permutations=200,partitions=result,
                 both_spatial_partitions_pass=all(v["predeclared_2d_check_passed"] for v in result.values()),
                 scope="Static land, one acquired IW3 burst; 320 m sampling grid. No mobile-object verification.")
    (ROOT/"result.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
