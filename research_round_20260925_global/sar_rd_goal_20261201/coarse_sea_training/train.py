"""Add one matched negative-slot control and verify the two earlier source ensembles."""
from pathlib import Path
import os
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
CACHE=DATA/HERE.name
EARLY=PROJECT/"source_sea_background"
sys.path.insert(0,str(EARLY))
import experiment as prior

MODES=("centered","sea_background","repeated_nonship")


def read(file):
    return json.loads(file.read_bytes())


def store(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def get_network(mode,seed):
    f=(CACHE if mode=="repeated_nonship" else EARLY/"private")/f"{mode}_{seed}.pt"
    net=prior.network()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net.eval()


def features():
    with np.load(prior.BASE/"private/coarse_source.npz",allow_pickle=False) as ref:
        x,y,scene,h=prior.relative(ref["power"]),ref["y"],ref["scene"],ref["held"]
    with np.load(EARLY/"private/weak.npz",allow_pickle=False) as weak:
        w,wscene,wh=prior.relative(weak["power"]),weak["scene"],weak["held"]
    roster=read(prior.BASE/"scale.json")["scenes"]
    hx=np.concatenate((x[h],w[wh]))
    hy=np.r_[y[h],np.full(wh.sum(),2)]
    hg=np.r_[scene[h],wscene[wh]]
    days=np.array([roster[s]["source_day"] for s in hg])
    fit=(x[~h],y[~h],scene[~h],w[~wh],wscene[~wh])
    assert x[~h].shape==(502,3,3) and w[~wh].shape==(576,3,3) and hx.shape==(459,3,3)
    assert set(days)=={"20200427","20200527","20200620"}
    return fit,(hx,hy,days)


def mapping(y,scene,wscene,seed):
    # One negative object for each weak-patch ID, fixed across all its presentations.
    rng=np.random.default_rng(20261202+seed)
    indices=np.full(len(wscene),-1)
    for s in np.unique(wscene):
        pool=np.flatnonzero((scene==s)&(y==0))
        places=np.flatnonzero(wscene==s)
        assert len(pool)>0 and len(pool)<=len(places)
        indices[places]=np.resize(rng.permutation(pool),len(places))
    assert np.all(indices>=0) and np.all(y[indices]==0) and np.array_equal(scene[indices],wscene)
    return indices


def describe(y,p,cal,threshold):
    return dict(threshold=threshold,source_calibration=prior.measures(y[cal],p[cal],threshold),
                final_source_date=prior.measures(y[~cal],p[~cal],threshold),
                known_objects=prior.measures(y[y!=2],p[y!=2],threshold),
                ship_vs_weak=prior.measures(y[y!=0],p[y!=0],threshold))


def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    (x,y,g,weak,wg),(hx,hy,days)=features()
    cal=np.isin(days,["20200427","20200527"])
    old=read(EARLY/"source.json")["models"]
    historical=read(PROJECT/"october_model_transfer/registration.json")
    training={};all_modes={}
    for s in prior.SEEDS:
        idx=mapping(y,g,wg,s)
        net,rec=prior.fit(x,y,g,x[idx],wg,s,"sea_background")
        ref=old["sea_background"]["seeds"][str(s)]
        assert all(rec[k]==ref[k] for k in ("initial_parameters_sha256","sample_and_augmentation_order_sha256","presentations"))
        slots=rec["presentations"]
        training[str(s)]=dict(initial_and_schedule_match=True,original_positive_slots=slots["positive"],
                              original_clear_negative_slots=slots["explicit_nonship"],replaced_clear_negative_slots=slots["weak_background"],
                              distinct_objects_mapped=int(len(np.unique(idx))),distinct_weak_patch_indices=len(idx))
        torch.save(net.state_dict(),CACHE/f"repeated_nonship_{s}.pt")
    for mode in MODES:
        pred=[];individual={}
        for s in prior.SEEDS:
            net=get_network(mode,s)
            if mode in old:
                assert prior.receipt(net)==historical["model_parameter_digests"][mode][str(s)]
            p=prior.scores(net,hx)
            pred.append(p)
            # Apply the same two-date rule to each single-seed diagnostic.
            t=prior.select_threshold(hy[cal],p[cal].astype(float))
            individual[str(s)]=describe(hy,p.astype(float),cal,t)
        p=np.mean(pred,axis=0).astype(float)
        t=prior.select_threshold(hy[cal],p[cal])
        results=describe(hy,p,cal,t)
        if mode in old:
            assert t==historical["thresholds"][mode]==old[mode]["fixed_source_threshold"]
            assert results["source_calibration"]==old[mode]["calibration"]
            assert results["final_source_date"]==old[mode]["last_holdout"]
            assert results["known_objects"]==old[mode]["original_objects_only"]
            assert results["ship_vs_weak"]==old[mode]["ships_vs_weak_only"]
        results["per_seed"]=individual
        all_modes[mode]=results
    store("source.json",dict(fit_dates=9,fit_known_ships=286,fit_known_nonships=216,fit_weak_windows=576,
            calibration_days=["20200427","20200527"],late_source_day="20200620",new_control=training,
            training_steps_per_seed=192,batch_size=32,trainable_parameters=sum(p.numel() for p in net.parameters()),
            no_target_read=True,modes=all_modes))


if __name__=="__main__":
    main()
