"""Use natural windows for event classification and retrieval, with a matched 400 m support sensitivity."""
import argparse
from pathlib import Path

import numpy as np
import torch
from train import ARMS,HERE,PRIOR,fit
from support import transform


def run(data):
    assert (HERE/"thresholds.json").exists()
    torch.set_num_threads(2)
    ref=__import__("json").loads((PRIOR/"window_results.json").read_bytes())
    mask=np.zeros((32,32),dtype=bool);mask[6:26,6:26]=True
    days={d:fit.windows(d) for d in fit.CHECK}
    arms=(*fit.ARMS,*ARMS)
    details={};ensemble={};support={d:{} for d in fit.CHECK[-2:]}
    for arm in arms:
        folder=data/(PRIOR.name if arm in fit.ARMS else HERE.name)
        probs={d:[] for d in days};details[arm]={}
        for seed in fit.SEEDS:
            net=fit.Encoder()
            net.load_state_dict(torch.load(folder/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True))
            net.eval()
            per={}
            for d,obs in days.items():
                p,a=fit.encode(net,obs["rd"]);_,b=fit.encode(net,obs["focused"])
                sim=a@b.T
                per[d]=dict(classification=fit.assess(obs["y"],p),all=fit.retrieve(sim,obs["y"],False),
                            within_class=fit.retrieve(sim,obs["y"],True))
                probs[d].append(p)
                if arm in fit.ARMS:
                    assert ref["seeds"][str(seed)][arm]["by_day"][d]==per[d]
                if d not in support:
                    continue
                where=support[d].setdefault(arm,{"all":[],"center":[],"outside":[]})
                where["all"].append(per[d]["within_class"])
                for name,keep in (("center",mask),("outside",~mask)):
                    _,a=fit.encode(net,transform(obs["rd"],keep))
                    _,b=fit.encode(net,transform(obs["focused"],keep))
                    where[name].append(fit.retrieve(a@b.T,obs["y"],True))
            details[arm][seed]=per
        means={d:np.mean(p,axis=0) for d,p in probs.items()}
        ensemble[arm]={d:fit.assess(days[d]["y"],means[d]) for d in days}
        later=fit.CHECK[-3:]
        ensemble[arm]["later_three"]=fit.assess(np.concatenate([days[d]["y"] for d in later]),
                                                np.concatenate([means[d] for d in later]))
        if arm in fit.ARMS:
            assert ensemble[arm]==ref["ensemble"][arm]
    fit.save(HERE/"window_results.json",dict(per_seed=details,ensemble=ensemble,same_class_support=support,
             all_preexisting_natural_window_results_reproduced=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);run(p.parse_args().data)
