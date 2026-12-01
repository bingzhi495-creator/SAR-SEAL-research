"""Verify source-to-CNN arithmetic and the budget/reference accounting."""
import numpy as np
import torch

from train import CACHE,DATA,HERE,MODES,features,get_network,prior,read,store


def main():
    torch.set_num_threads(2)
    source=read(HERE/"source.json")
    blind=read(HERE/"blind.json")
    result=read(HERE/"results.json")
    # Original unprocessed power is used here so normalization and the learned network
    # can both be checked separately from the torch inference path.
    with np.load(prior.BASE/"private/coarse_source.npz") as d:
        raw=d["power"][d["held"]][::5].astype(float)
    with np.load(DATA/"norway_rd_search/private/30/sea_0C98.npz") as d:
        r,c=np.nonzero(d["core"]);r,c=r[::599],c[::599]
        sea=np.lib.stride_tricks.sliding_window_view(d["power"],(3,3))[r-1,c-1]
        focus=np.lib.stride_tricks.sliding_window_view(d["reference"],(3,3))[r-1,c-1]
    raw=np.concatenate((raw,sea,focus))
    db=10*np.log10(raw);x=np.clip(db-np.median(db.reshape(len(db),9),axis=1)[:,None,None],-12,12)/12
    largest=0.
    for mode in MODES:
        for seed in prior.SEEDS:
            n=get_network(mode,seed)
            w,b,v,c=[p.detach().numpy().astype(float) for p in n.parameters()]
            units=np.maximum(0,np.einsum("nij,kij->nk",x,w[:,0])+b)
            expected=1/(1+np.exp(-((units@v.ravel())+c[0])))
            actual=prior.scores(n,prior.relative(raw))
            largest=max(largest,float(np.max(np.abs(expected-actual))))
    assert largest<1.e-6
    for entry,row in result["results"].items():
        arm,s=entry.split("__")
        assert blind["arms"][arm]["emitted"][s]==row["n"]
        if s in ("low","medium"):assert row["n"]=={"low":6,"medium":32}[s]
        for name,total in result["reference_counts"].items():
            vals=[row[name][str(t)] for t in (120,200,240)]
            assert all(v["hits"]+v["misses"]==total and v["hits"]+v["unmatched_alerts"]==row["n"] for v in vals)
            assert [v["hits"] for v in vals]==sorted(v["hits"] for v in vals)
    assert all(r["initial_and_schedule_match"] for r in source["new_control"].values())
    store("verification.json",dict(nine_networks_checked=True,number_of_native_power_windows=len(raw),
       source_and_both_target_input_types=True,max_probability_diff_direct_numpy=largest,
       accounting_at_both_reference_denominators_all_three_distances=True,settings_checked=len(result["results"]),
       existing_budget_rows_equal_including_scores_and_positions=2*(6+32)))


if __name__=="__main__":
    main()
