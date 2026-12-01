"""Equal-duration, date- and class-exposure-matched training with new measured bags."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"native_rd_crop_classification"),str(HERE.parent/"native_rd_stratified_training")]
from fit import DAYS, SEEDS, Net, batches, evaluate, metrics, partitions
from train_pairs import stratified


def distances(latlon):
    a,b=np.deg2rad(latlon).T
    return 6371008.8*np.column_stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)))


def schedules(z,ex,seed):
    train=partitions(z)[0];n=len(train)
    day=np.r_[z["day"],ex["day"]];y=np.r_[z["y"],ex["y"]];sw=np.r_[z["swath"],ex["swath"]]
    orig=batches(train,seed)
    rng=np.random.default_rng(seed+31117)
    substitute_rng=np.random.default_rng(seed+43219)
    replaced=np.arange(len(day))
    expanded=np.empty_like(orig)
    for d in DAYS[:5]:
        for c in [0,1]:
            oldpool=np.flatnonzero((z["day"]==d)&(z["y"]==c))
            newpool=np.flatnonzero((day==d)&(y==c))
            assert len(oldpool)>0
            slot=(day[orig]==d)&(y[orig]==c)
            expanded[slot]=rng.choice(newpool,size=slot.sum(),replace=True)
            additions=newpool[newpool>=n]
            replaced[additions]=substitute_rng.choice(oldpool,size=len(additions),replace=True)
    rep=replaced[expanded]
    assert np.array_equal(rep[expanded<n],expanded[expanded<n])
    assert np.array_equal(y[orig],y[expanded]) and np.array_equal(y[orig],y[rep])
    assert np.array_equal(day[orig],day[expanded]) and np.array_equal(day[orig],day[rep])
    rolls={"single":orig,"expanded":expanded,"single_repeated":rep}
    out={}
    for k,ix in rolls.items():
        u=np.unique(ix);new=u[u>=n]
        out[k]=dict(unique=int(len(u)),unique_extra=len(new),unique_extra_positive=int(y[new].sum()),
            unique_extra_negative=int((y[new]==0).sum()),exposures=int(ix.size),ship_exposures=int(y[ix].sum()),
            nonship_exposures=int((y[ix]==0).sum()),extra_exposures=int((ix>=n).sum()),
            by_swath_and_class=dict(Counter("IW"+str(w)+"_"+str(int(l)) for w,l in zip(sw[ix.ravel()],y[ix.ravel()]))))
    return rolls,out


def fit(x,y,ix,seed,prior_fraction):
    torch.manual_seed(seed);net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    tensor=torch.from_numpy(x[:,None]);target=torch.from_numpy(y.astype("f4"))
    weight=torch.tensor(prior_fraction)
    for batch in ix:
        loss=F.binary_cross_entropy_with_logits(net(tensor[batch]),target[batch],pos_weight=weight)
        opt.zero_grad();loss.backward();opt.step()
    net.eval()
    with torch.inference_mode():
        # Keep the same 64-sample last-batch shape as the single-instance reproduction.
        return torch.cat([net(t).sigmoid() for t in tensor[:531].split(64)]).numpy()


def main(cohort,extra,original,cache,output):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    with np.load(cohort,allow_pickle=False) as z,np.load(extra,allow_pickle=False) as ex,np.load(original,allow_pickle=False) as base:
        tr,cal,late,far=partitions(z);assert (tr.sum(),cal.sum(),late.sum())==(298,79,154)
        assert (ey:=ex["y"]).sum()>=10 and (ey==0).sum()>=10 and len(set(ex["day"]))>=2
        x=np.concatenate((z["x"],ex["x"]));y=np.r_[z["y"],ey]
        assert set(ex["key"]).isdisjoint(z["key"]) and set(ex["day"]).issubset(DAYS[:5])
        geo=distances(np.column_stack([z["lat"],z["lon"]]))
        chord=cKDTree(distances(ex["event_latlon"])).query(geo)[0]
        dist=2*6371008.8*np.arcsin(np.clip(chord/(2*6371008.8),0,1))
        far_all=far & (dist>=2100.)
        powers={};exposure={};repro={}
        for seed in SEEDS:
            roll,exposure[seed]=schedules(z,ex,seed)
            for name,stack in roll.items():
                score=fit(x,y,stack,seed,float((z["y"][tr]==0).sum()/z["y"][tr].sum()))
                powers[name+"_"+str(seed)]=score
                if name=="single":
                    diff=float(np.max(np.abs(base["true_"+str(seed)]-score)))
                    assert diff<1.e-6
                    repro[seed]=diff
                print(seed,name,flush=True)
        for name in ["single","expanded","single_repeated"]:
            powers[name]=np.mean([powers[name+"_"+str(s)].astype("f8") for s in SEEDS],axis=0)
        result={}
        for name,sc in powers.items():
            report=evaluate(z,sc);masks={"later":late,"later_far":far,"far_all_training_events":far_all}
            masks.update({d:daymask for d in DAYS[7:] if (daymask:=(z["day"]==d)).any()})
            groups={g:metrics(z["y"][ix],sc[ix],report["calibrated_cut"]) for g,ix in masks.items()}
            result[name]=dict(calibrated_cut=report["calibrated_cut"],groups=groups,
                stratified={g:stratified(z,sc,ix) for g,ix in masks.items()})
        np.savez(cache/"scores.npz",**powers)
        np.save(cache/"far_all_training_events.npy",far_all)
    output.write_text(json.dumps(dict(training=exposure,max_original_score_diff_by_seed=repro,results=result),
        indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["cohort","extra","original","cache","output"]:p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();main(a.cohort,a.extra,a.original,a.cache,a.output)
