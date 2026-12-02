"""Recompute a deterministic sample of kept CNN peaks with scalar-model algebra."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import experiment as exp


def direct(patches, models):
    log = 10*np.log10(patches)
    x = np.clip(log-np.median(log,axis=(1,2),keepdims=True),-12,12).reshape(-1,9)/12
    scores = []
    for model in models:
        conv, head = model[0],model[-1]
        activations = np.maximum(0,x@conv.weight.detach().numpy().reshape(8,9).T+conv.bias.detach().numpy())
        logit = activations@head.weight.detach().numpy().ravel()+float(head.bias.detach())
        scores.append(1/(1+np.exp(-logit)))
    return np.mean(scores,axis=0)


def main():
    here = Path(__file__).resolve().parent
    reg = exp.ex.read(here/"blind.json")
    res = exp.ex.read(here/"results.json")
    path = exp.CACHE/"ranked.npz"
    assert exp.ex.sha(path)==reg["sha256"] and exp.ex.sha(here/"blind.json")==res["blind_sha256"]
    meta,_ = exp.ex.domain(exp.DAY)
    nets,_ = exp.checkpoints(exp.ex.PROJECT,exp.bind(exp.ex.PROJECT)[0])
    checks = {}
    with np.load(path) as archive:
        for k in (*exp.PHASES,"union"):
            ranked = archive[k]
            assert len(ranked)==reg["model_sets"][k]["kept"]
            assert np.all(np.diff(ranked[:,3])<=0) and not cKDTree(ranked[:,1:3]).query_pairs(240)
            for setting in ("low","medium","source_threshold","full"):
                row=res["models"][k][setting]
                for counts in row["by_radius_m"].values():
                    assert counts["matches"]+counts["misses"]==14
                    assert counts["matches"]+counts["unassociated"]==row["alarms"]
            if k=="union":
                continue
            dy,dx=map(int,k)
            sample=ranked[np.linspace(0,len(ranked)-1,48,dtype=int)]
            residual=np.full(len(sample),np.inf)
            for g,entry in zip(meta["groups"],meta["parts"]):
                ids=np.flatnonzero(sample[:,0]==g)
                if not len(ids):
                    continue
                for part in entry["parts"]:
                    p=exp.ex.DATA/"october_subcell_sampling"/str(g)/f"means_{part['suffix']}.npz"
                    with np.load(p) as z:
                        xy=z["xy"][dy::2,dx::2]
                        power=z["power"][dy::2,dx::2]
                        mask=z["eligible"][dy::2,dx::2]
                    rr,cc=np.nonzero(mask)
                    dist,ix=cKDTree(xy[rr,cc]).query(sample[ids,1:3])
                    good=dist<1e-7
                    if good.any():
                        r,c=rr[ix[good]],cc[ix[good]]
                        windows=np.lib.stride_tricks.sliding_window_view(power,(3,3))[r-1,c-1]
                        value=direct(windows,nets["sea_background"])
                        residual[ids[good]]=np.minimum(residual[ids[good]],np.abs(value-sample[ids[good],3]))
            assert np.max(residual)<1e-6
            checks[k]=dict(verified=len(sample),max_abs_direct_probability_error=float(residual.max()))
    old=exp.ex.read(here.parent/"scandinavia_candidate_context"/f"results_{exp.DAY}.json")
    for new,prev in (("low","low"),("medium","medium"),("source_threshold","source_count")):
        for radius in ("120","240"):
            a=res["models"]["00"][new]["by_radius_m"][radius]
            b=old["working_points"][prev]["measures"]["cnn"][radius]
            assert a["matches"]==b["hits"] and a["unassociated"]==b["unassociated"]
    exp.ex.save(here/"verification.json",dict(aggregate_counts_reconciled=True,all_centers_separated_240m=True,
                unchanged_source_weights=True,older_cnn_reproduced_at_low_medium_source_budgets=True,sample=checks))


if __name__=="__main__":
    main()
