"""Match the exact weak-slot positions, dates, swaths and distinct-instance repetition profiles."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch

from quality import HERE,OLD
from train import DAYS,SEEDS,source_data,empty_views,fit,save

ARMS=("high_support","unrestricted_matched")


def schedules(data,seed,day,swath,weakday,weaksw,high,n):
    old=data/OLD.name
    ordinary=np.load(old/f"original_{seed}_schedule.npy")
    previous=np.load(old/f"empty_{seed}_schedule.npy")
    old_slots=(previous>=n)
    both={k:ordinary.copy() for k in ARMS}
    stats={}
    for di,d in enumerate(DAYS[:5]):
        for wi,s in enumerate(("1","2","3")):
            m=old_slots&(day[ordinary]==d)&(swath[ordinary]==s)
            pos=np.flatnonzero(m.ravel())
            ids=np.flatnonzero((weakday==d)&(weaksw==s))
            admissible=ids[high[ids]]
            old_unique=np.unique(previous[m]-n)
            count=min(len(old_unique),len(admissible),len(pos))
            info=dict(old_weak_slots=len(pos),old_unique=len(old_unique),available_all=len(ids),available_high=len(admissible),
                      new_weak_slots=len(pos) if count else 0,unique_per_new_arm=count,fallback_slots=0 if count else len(pos))
            stats[d+"/IW"+s]=info
            if not count:continue
            rng=np.random.default_rng(np.random.SeedSequence([39191,seed,di,wi]))
            sorted_pool=rng.permutation(ids)
            use={"high_support":sorted_pool[high[sorted_pool]][:count],"unrestricted_matched":sorted_pool[:count]}
            source=np.concatenate([rng.permutation(count) for _ in range((len(pos)+count-1)//count)])[:len(pos)]
            for arm in ARMS:both[arm].ravel()[pos]=n+use[arm][source]
            assert np.all(high[use["high_support"]])
            assert np.array_equal(np.sort(np.unique(both["high_support"].ravel()[pos],return_counts=True)[1]),
                                  np.sort(np.unique(both["unrestricted_matched"].ravel()[pos],return_counts=True)[1]))
            info.update(shared_unique_across_arms=len(set(use["high_support"])&set(use["unrestricted_matched"])),
                        unrestricted_high_unique=int(high[use["unrestricted_matched"]].sum()),
                        unrestricted_high_slots=int(high[use["unrestricted_matched"]][source].sum()),
                        identical_inputs_same_slots=int(np.sum(use["high_support"][source]==use["unrestricted_matched"][source])))
    h=both["high_support"];u=both["unrestricted_matched"]
    assert (h>=n).any() and np.array_equal(h>=n,u>=n) and np.array_equal(ordinary[~(h>=n)],h[~(h>=n)])
    return both,stats


def main(data):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    x,y,d,sw,keys,orig,prior=source_data(data);n=len(y)
    ex,ed,ek,es,ef,ec=empty_views(data)
    with np.load(data/HERE.name/"support.npz") as q:high=q["high"][ef]
    x=np.concatenate((x,ex[ef]));long_y=np.r_[y,np.zeros(ef.sum(),dtype=y.dtype)]
    ed,es=ed[ef],es[ef];cache=data/HERE.name
    trials={};summary={}
    for seed in SEEDS:
        plans,stats=schedules(data,seed,d,sw,ed,es,high,n)
        summary[str(seed)]=stats
        for a,indices in plans.items():
            assert indices.shape==(120,32) and np.array_equal(long_y[indices],y[orig[seed]])
            model=fit(x,long_y,indices,prior,seed)
            name=f"{a}_{seed}"
            torch.save(model.state_dict(),cache/(name+".pt"));np.save(cache/(name+"_schedule.npy"),indices)
            ids=indices[indices>=n]-n
            trials[name]=dict(weak_slots=len(ids),weak_distinct=len(np.unique(ids)),weak_high_slots=int(high[ids].sum()),
                              weak_high_distinct=int(high[np.unique(ids)].sum()),distinct_seen=len(np.unique(indices)),
                              positive_slots=int(long_y[indices].sum()),negative_slots=int((long_y[indices]==0).sum()))
            print(name,flush=True)
    save(HERE/"training.json",dict(trials=trials,strata=summary,number_of_new_fits=6,steps_per_fit=120,batch=32,
        earlier_full_reference_schedules=True,no_weights_updated_from_late_inputs=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

