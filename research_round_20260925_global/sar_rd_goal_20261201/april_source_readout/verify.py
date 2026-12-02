"""Recover both calibrated rankings from their published definition without the apply routine."""
import numpy as np
from scipy.special import expit

import deploy as study


def main():
    reg=study.ex.read(study.HERE/"blind.json")
    result=study.ex.read(study.HERE/"results.json")
    parameters=study.ex.read(study.ex.DATA/"focused_source_consensus/readout.json")["readouts"]["ensemble"]
    assert study.ex.sha(study.ex.DATA/"focused_source_consensus/readout.json")==reg["source_readout_sha256"]==study.HASH
    assert study.ex.sha(study.CACHE/"features.npy")==reg["feature_sha256"]
    assert study.ex.sha(study.CACHE/"ranked.npz")==reg["sha256"]
    assert study.ex.sha(study.HERE/"blind.json")==result["blind_sha256"]
    f=np.load(study.CACHE/"features.npy",allow_pickle=False)
    # Scalar polynomial and consensus log-odds, computed independently of the source deployment implementation.
    p=np.clip(f,1e-5,1-1e-5)
    u=np.log(p)-np.log(1-p)
    residual={}
    order_overlap={}
    with np.load(study.CACHE/"ranked.npz",allow_pickle=False) as arch:
        original=arch["old_probability"]
        np.testing.assert_array_equal(f[:,0],original[:,3])
        idmap={tuple(row):j for j,row in enumerate(original[:,:3])}
        for k in study.HEADS:
            pars=parameters["models"][k]
            values=(u if k=="consensus_logit" else np.stack((u[:,0],u[:,0]*u[:,0],u[:,0]*u[:,0]*u[:,0]),axis=1))
            linear=np.full(len(f),pars["intercept"],dtype=float)
            for j in range(3):
                linear+=(values[:,j]-pars["mean"][j])*pars["weights"][j]/pars["scale"][j]
            prob=expit(linear)
            ranked=arch[k]
            idx=np.fromiter((idmap[tuple(row)] for row in ranked[:,:3]),dtype=int,count=len(ranked))
            np.testing.assert_array_equal(np.sort(idx),np.arange(len(f)))
            error=np.abs(prob[idx]-ranked[:,3])
            assert error.max()<2e-14
            residual[k]=float(error.max())
            order_overlap[k]={m:int(len(set(idx[:n])&set(range(n)))) for m,n in reg["budgets"].items()}
            assert np.all(np.diff(ranked[:,3])<=0)
            assert int((prob>=study.CUTS[k]).sum())==reg["count_above_source_threshold"][k]
            for mode,row in result["rows"][k].items():
                for gate,m in row["by_radius_m"].items():
                    assert m["matches"]+m["misses"]==34 and m["matches"]+m["unassociated"]==row["alarms"]
                    if mode=="full":
                        assert m["matches"]==result["rows"]["old_probability"]["full"]["by_radius_m"][gate]["matches"]
    study.ex.save(study.HERE/"verification.json",dict(source_and_target_digests_verified=True,
           all_finite_probabilities_checked=len(f),same_target_candidate_sets=True,all_association_denominators_reconciled=True,
           independent_probability_max_abs_error=residual,shared_positions_relative_to_uncalibrated_order=order_overlap))


if __name__=="__main__":
    main()
