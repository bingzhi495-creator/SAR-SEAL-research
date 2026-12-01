"""Use the prior sea scorer, carrying every natural model and geographically unsupported fallback forward."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from train import ARMS,HERE,fit
import sea as original


def apply(data,days):
    torch.set_num_threads(2)
    cache=data/HERE.name
    orig=data/"focused_identity_full_sea"
    old=data/fit.HERE.name
    for d in days:
        with np.load(orig/f"{d}_vh_rank.npz") as z:
            coords,valid,x=[z[k] for k in ("coords","valid","rank")]
        by_coord={tuple(c):i for i,c in enumerate(coords)}
        assert len(by_coord)==len(coords) and x.shape==(valid.sum(),32,32)
        probabilities={}
        for arm in ARMS:
            p=[]
            for seed in fit.SEEDS:
                net=fit.Encoder()
                net.load_state_dict(torch.load(cache/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True))
                p.append(fit.encode(net.eval(),x)[0])
            q=np.full(len(coords),np.nan)
            q[valid]=np.mean(p,axis=0)
            assert np.all((q[valid]>0)&(q[valid]<1))
            probabilities[arm]=q
        for bank in (("full","external") if d in original.LATER else ("full",)):
            with np.load(old/f"{d}_{bank}.npz") as z:
                fields={k:z[k] for k in z.files}
            loc,complete,base=[fields[k] for k in ("coords","complete","baseline")]
            ix=np.array([by_coord[tuple(v)] for v in loc])
            assert np.array_equal(coords[ix],loc) and np.array_equal(valid[ix],complete)
            log_base=-np.logaddexp(0.,-base)
            for arm,q in probabilities.items():
                s=log_base.copy()
                s[complete]+=.25*np.log(2*q[ix[complete]])
                assert np.array_equal(s[~complete],log_base[~complete])
                fields[arm]=s
            np.savez_compressed(cache/f"{d}_{bank}.npz",**fields)
        print(d,"complete RD windows",len(x),"total candidates",len(coords),flush=True)


def run(data,stage):
    original.scan.geolibs()
    prior_models=original.MODELS
    prior_dir=original.HERE
    if stage=="late":
        assert (HERE/"thresholds.json").exists()
    apply(data,original.EARLY if stage=="july" else original.LATER)
    with patch.multiple(original,HERE=HERE,MODELS=(*prior_models,*ARMS)):
        if stage=="july":
            original.calibrate(data)
        else:
            original.evaluate(data)
    if stage=="july":
        old=original.get(prior_dir/"thresholds.json")
        new=original.get(HERE/"thresholds.json")
        assert old["ships"]==new["ships"] and all(old["locks"][k]==new["locks"][k] for k in prior_models)
    else:
        old=original.get(prior_dir/"sea_results.json")
        new=original.get(HERE/"sea_results.json")
        for od,nd in [(old["pooled"],new["pooled"])]+[(old["by_date"][d],new["by_date"][d]) for d in original.LATER]:
            for scope,values in od.items():
                assert values["ships"]==nd[scope]["ships"] and values["area_km2"]==nd[scope]["area_km2"]
                assert all(values["models"][k]==nd[scope]["models"][k] for k in prior_models)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("july","late"));p.add_argument("data",type=Path)
    args=p.parse_args();run(args.data,args.stage)
