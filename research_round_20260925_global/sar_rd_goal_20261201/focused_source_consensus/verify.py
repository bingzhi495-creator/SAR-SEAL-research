"""Audit source-only ensemble votes, ridge solutions, thresholds, and held-date ranks."""
import hashlib
import json
import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

import calibrate as target


def metrics(y, p):
    positive = y == 1
    n, m = positive.sum(), (~positive).sum()
    ranks = rankdata(p)
    auc = (ranks[positive].sum() - n*(n+1)/2)/(n*m)
    ix = np.argsort(-p,kind="stable")
    ordered, v = p[ix], positive[ix]
    ends = np.where(np.r_[ordered[:-1]!=ordered[1:],True])[0]
    tp = np.cumsum(v)[ends]
    ap = np.sum(np.diff(np.r_[0,tp]) * tp / (1+ends)) / n
    return dict(auc=float(auc),ap=float(ap))


def main():
    target.torch.set_num_threads(1)
    summary = target.read(target.HERE/"results.json")
    path = target.WORK/"readout.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == summary["calibration_agreement_artifact_sha256"]
    assert hashlib.sha256((target.HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest() == summary["protocol_sha256"]
    params = target.read(path)["readouts"]["ensemble"]
    day, y, stack, ctrs, _ = target.source()
    v = stack.astype("float32").mean(0).astype(float).reshape(len(y),4,4)
    c = ctrs.astype("float32").mean(0).astype(float)
    # Missing peripheral windows are ignored within each parity at the target
    # too. Record the underlying support independently of four-parity support.
    finite_per_object=np.isfinite(v).sum(axis=(1,2))
    features = []
    for vv in v:
        a,b = np.unravel_index(np.nanargmax(vv[1:3,1:3]),(2,2))
        ctr = vv[a+1,b+1]
        same_row = np.nanmean([vv[a+1,b],vv[a+1,b+2]])
        same_col = np.nanmean([vv[a,b+1],vv[a+2,b+1]])
        diag = np.nanmean([vv[a,b],vv[a+2,b],vv[a,b+2],vv[a+2,b+2]])
        four = np.array([ctr,same_row,same_col,diag])
        features.append((ctr,four.sum()/4,np.partition(four,2)[2]))
    features = np.asarray(features)
    independently_measured = np.column_stack([c,features])
    check, complete = target.contextual(v.reshape(len(y),16),c)
    max_difference = float(np.max(np.abs(check-independently_measured)))
    assert complete.all() and max_difference<1e-14
    cal, test = day!="20200620", day=="20200620"
    scores = dict(zip(target.AXES,independently_measured.T))
    gradients = {}
    for head in target.HEADS:
        p = params["models"][head]
        x = logit(np.clip(features,1e-5,1-1e-5))
        if head=="anchor_logit_cubic":
            x = np.stack([x[:,0]**j for j in (1,2,3)],axis=1)
        np.testing.assert_allclose(x[cal].mean(axis=0),p["mean"],rtol=1e-11,atol=1e-11)
        np.testing.assert_allclose(x[cal].std(axis=0),p["scale"],rtol=1e-11,atol=1e-11)
        std = (x-p["mean"])/p["scale"]
        scores[head] = expit(std @ np.array(p["weights"]) + p["intercept"])
        t = y[cal]
        w = np.array([(.5 if label==1 else .25)*len(t)/(t==label).sum() for label in t])
        residual = (scores[head][cal]-(t==1))*w
        gradient = np.r_[residual.sum(),std[cal].T@residual + p["weights"]]/len(t)
        gradients[head]=float(np.linalg.norm(gradient,ord=np.inf))
        assert gradients[head]<1e-5
    n_metrics = 0
    for k,p in scores.items():
        rows = summary["readouts"]["ensemble"]["measurements"]["20200620"][k]
        thr = params["thresholds"][k]
        for group in (0,2):
            assert (p[cal & (y==group)]>=thr+1e-12).mean()<=.05
        # Check closest attainable scores, robust to sub-ULP logit recomputation.
        threshold_candidates = np.unique(np.r_[p[cal],np.nextafter(max(p[cal]),np.inf)])
        for t in threshold_candidates:
            if all((p[cal & (y==group)]>=t).mean()<=.05 for group in (0,2)):
                assert abs(t-thr)<1e-12
                break
        for label, vlabel in (("ship",1),("explicit",0),("weak",2)):
            assert int((test & (y==vlabel) & (p>=thr)).sum())==rows["locked"][label]
        for name, elig in (("all",test),("explicit",test & (y!=2)),("weak",test & (y!=0))):
            r = metrics(y[elig],p[elig])
            for metric,value in r.items():
                assert abs(value-rows[name][metric])<1e-12
                n_metrics+=1
    out = dict(unique_items=len(y),fit=int(cal.sum()),last_date=int(test.sum()),
        all_four_phase_channel_means_present=int(complete.sum()), original_sources_reopened=True,
        objects_by_number_of_finite_shifted_source_windows={str(i):int((finite_per_object==i).sum())
            for i in np.unique(finite_per_object)},
        ensemble_feature_max_abs_error=max_difference, average_ridge_optimality_max_abs=gradients,
        heldout_scalar_rank_metrics_independently_reproduced=n_metrics,
        six_calibration_thresholds_and_eighteen_heldout_threshold_counts_reproduced=True,
        source_only=True, reprocessed_target_data=False)
    target.write(target.HERE/"verification.json",out)


if __name__=="__main__":
    main()
