"""Independent masked Pearson-by-convolution, lag-sign fixture and range-reference census."""
import ast
import json
from collections import Counter
import numpy as np
from scipy.signal import correlate,correlation_lags
from registration import detrend,xcorr,prepare
from axis import HERE,ROOT,DATA,OUT,SOURCE,save


def moments(a,b):
    ma=np.isfinite(a).astype(float);mb=np.isfinite(b).astype(float)
    a=np.nan_to_num(a);b=np.nan_to_num(b)
    # scipy correlate(B,A) is positive lag for a feature at larger index in B.
    def cross(x,y):return correlate(y,x,mode="full",method="direct")
    n=cross(ma,mb)
    left=cross(a,mb);right=cross(ma,b)
    count=np.maximum(n,1)
    cv=cross(a,b)-left*right/count
    va=cross(a*a,mb)-left**2/count
    vb=cross(ma,b*b)-right**2/count
    d=np.sqrt(va.clip(0)*vb.clip(0))
    lags=correlation_lags(len(b),len(a))
    return np.divide(cv,d,out=np.full(len(cv),np.nan),where=(n>=100)&(d>1e-10))[abs(lags)<=80]


def main():
    # Purely synthetic registration test, separated from real observation counts.
    rng=np.random.default_rng(81290);a=rng.normal(size=512)
    for shift in (-17,0,26):
        b=np.roll(a,shift);b[:32]=np.nan
        assert np.argmax(moments(a,b))==80+shift
    xml_tree=ast.parse((SOURCE/"upstream_rc_labels.py").read_text(encoding="utf8"))
    qc={n.target.id:set(ast.literal_eval(n.value)) for n in xml_tree.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id.startswith("labels_visible")}
    z=np.load(DATA/"native_rd_crop_classification/derived/cohort.npz")
    early=np.isin(z["day"],prepare.DAYS[:5]);cal=np.isin(z["day"],prepare.DAYS[5:7])
    x=np.load(OUT/"axes.npz");p=np.load(OUT/"profiles.npz")
    assert np.array_equal(x["key"],p["key"]) and np.array_equal(x["key"],z["key"])
    o=x["nominal"];t=x["trace"]
    csvd=x["source_col_residual"];sd=x["safe_col_residual"];clip=x["bounds_clipped"]
    check=(~clip)&(abs(o-t)<=.5)&(abs(csvd)<=.5)&(abs(sd)<=.5)
    registered=np.array([f"VD_{k}_VH" in qc["labels_visible_on_rc_and_align"] for k in x["key"]])
    partial=np.array([f"VD_{k}_VH" in qc["labels_visible_on_rc_and_align_partly"] for k in x["key"]])
    eq=json.loads((HERE/"registration.json").read_text(encoding="utf8"))["overall"]
    f=p["focus"];r=p["total"];rows=[];error=0.;eligible=[]
    for i in np.flatnonzero(early):
        u=detrend(f[i],o[i]);v=detrend(r[i],o[i])
        fx=moments(u,v);rv=moments(u,v[::-1]);base=xcorr(u,v)
        assert np.all(np.isfinite(fx)==np.isfinite(base))
        if not np.isfinite(fx).any() or not np.isfinite(rv).any():continue
        error=max(error,float(np.nanmax(abs(fx-base))))
        lag=np.nanargmax(fx)-80
        rows.append([lag,np.nanmax(fx),np.nanmax(rv)])
        eligible.append(i)
    a=np.array(rows);lag,corr,rev=a.T
    assert eq["n"]==len(rows) and eq["peak_within_8"]==int((abs(lag)<=8).sum()) and eq["peak_within_24"]==int((abs(lag)<=24).sum())
    assert eq["forward_higher_than_reversed"]==int((corr>rev).sum()) and error<1e-10
    # Establish the centre shortcut as a property of focused labels, without grading
    # any native-domain prediction against a label whose transfer was not verified.
    def census(s):
        def n(mask):return int((s&mask).sum())
        return dict(n=int(s.sum()),ship=n(z["y"]==1),nonship=n(z["y"]==0),
            uncropped=n(~clip),reconstructed_reference_inside=n((t>=0)&(t<=511)),
            csv_xml_exact=n(csvd==0),source_csv_within_8=n(abs(csvd)<=8),source_csv_within_24=n(abs(csvd)<=24),
            safe_projected_within_half=n(abs(sd)<=.5),all_three_coordinates_within_half_and_no_edge=n(check),
            publisher_visible_align_list=n(registered),publisher_partly_align_list=n(partial),publisher_in_both=n(partial&registered),
            focused_nominal_abs_distance_from_midpoint_bins_0_64_128_256=[n(abs(o-255.5)<64),n((abs(o-255.5)>=64)&(abs(o-255.5)<128)),n(abs(o-255.5)>=128)])
    save("verification.json",dict(independent_test_positive_lag_means_RD_feature_at_higher_distance_column=True,
        real_forward_curves_recomputed=len(rows),max_correlation_disagreement=error,
        by_split={k:census(v) for k,v in {"early":early,"july_cal":cal,"later":~(early|cal),"all":np.ones(len(t),bool)}.items()},
        by_day={d:census(z["day"]==d) for d in prepare.DAYS},
        outcome="orientation_and_approximate_scene_registration_supported; per-object physical RD column unverified; no localization training, threshold or score",
        qualified_range_localization_training=0,qualified_range_localization_scored=0))

if __name__=="__main__":
    main()
