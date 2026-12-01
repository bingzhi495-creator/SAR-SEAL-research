"""Replay matched training and independently reconstruct source predictions by matrix multiplication."""
import json
import numpy as np
from scipy.special import expit
import torch
from model import MODES, SEEDS, COMBOS, SETTINGS, HERE, LOCAL, conditional, fit, relative, scores
from search import write_json


def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with np.load(LOCAL/"coarse_source.npz",allow_pickle=False) as d:
        x,y,g,held=relative(d["power"]),d["y"],d["scene"],d["held"]
    baseline=json.loads((HERE/"source.json").read_text())
    worst=0.
    for mode in MODES:
        predictions=[]
        for seed in SEEDS:
            net,receipt=fit(x[~held],y[~held],g[~held],seed,mode)
            assert receipt==baseline["seed_metrics"][f"{mode}_{seed}"]["training"]
            state=torch.load(LOCAL/f"{mode}_{seed}.pt",weights_only=True,map_location="cpu")
            assert all(torch.equal(state[k],v) for k,v in net.state_dict().items())
            h=np.maximum(0,x[held].reshape(-1,9)@state["0.weight"].numpy().reshape(8,9).T+state["0.bias"].numpy())
            pred=expit((h@state["3.weight"].numpy().T+state["3.bias"].numpy()).ravel())
            output=scores(net,x[held])
            worst=max(worst,float(np.max(np.abs(pred-output))))
            predictions.append(output)
        assert conditional(y[held],np.mean(predictions,axis=0))==baseline["ensemble"][mode]["source_holdout"]
    assert worst<2e-6
    j=json.loads((HERE/"results.json").read_text())
    validated=0
    for c in COMBOS:
        for s in SETTINGS:
            row=j["observations"][c][s]
            for radius in (120,240):
                rec=row[f"within_{radius}m"]
                assert rec["matches"]+rec["misses"]==j["unique_evaluable_references"]
                assert rec["matches"]+rec["unassociated"]==row["alarms"]
                assert sum(rec["matches_by_burst"].values())==rec["matches"]
                validated+=1
    write_json(HERE/"verification.json",dict(exact_training_replays=len(SEEDS)*len(MODES),
        independent_numpy_source_inference_max_error=worst, all_source_metrics_reproduced=True,
        complete_target_counts_and_radii_checked=validated))


if __name__=="__main__":
    run()
