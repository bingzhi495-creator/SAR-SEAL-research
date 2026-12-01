"""Apply frozen focused-only models at frozen source thresholds on the held development crops."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"native_rd_crop_classification"),str(HERE.parent/"native_rd_stratified_training"),
              str(HERE.parent/"native_rd_focus_transfer")]
from fit import Net,DAYS,SEEDS,metrics
from train_pairs import stratified
from focus_inputs import read,put


def main(data,cache,thresholds,results):
    cuts=read(thresholds)["cuts"]
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz",allow_pickle=False) as base, np.load(cache/"source.npz",allow_pickle=False) as src:
        late=np.isin(base["day"],DAYS[7:])
        assert np.array_equal(base["key"],src["key"]) and (src["y"][late]==-1).all()
        target={key:base[key][late] for key in ["key","day","swath","y"]}
        inputs=dict(rd=base["x"][late],focused=src["x"][late])
    far=np.load(data/"native_rd_crop_classification/derived/far.npy",allow_pickle=False)[late]
    strict=np.load(data/"native_rd_bag_expansion/derived/far_all_training_events.npy",allow_pickle=False)[late]
    groups=dict(later=np.ones(late.sum(),bool),later_far=far,far_all_training_events=strict)
    groups.update({d:target["day"]==d for d in DAYS[7:]})
    assert (int(late.sum()),far.sum(),strict.sum())==(154,83,62)
    scores={};rows={};repro={}
    with np.load(data/"native_rd_focus_transfer/scores.npz",allow_pickle=False) as original:
        for name,x in inputs.items():
            tensor=torch.from_numpy(x[:,None])
            for route in ["single","single_repeated","expanded"]:
                for s in SEEDS:
                    key=f"{route}_{s}"
                    net=Net();net.load_state_dict(torch.load(cache/(key+".pt"),map_location="cpu",weights_only=True))
                    net.eval()
                    with torch.inference_mode():
                        v=torch.cat([net(chunk).sigmoid() for chunk in tensor.split(64)]).numpy()
                    scores[name+"_"+key]=v
                    if route=="single":
                        prior=original[("sar_on_rd_" if name=="rd" else "sar_on_focus_")+str(s)][late]
                        diff=float(np.max(abs(prior-v)));assert diff<=1.e-6
                        repro[name+"_"+str(s)]=diff
                scores[name+"_"+route]=np.mean([scores[f"{name}_{route}_{s}"].astype("f8") for s in SEEDS],axis=0)
                for key in [route]+[route+"_"+str(s) for s in SEEDS]:
                    sc=scores[name+"_"+key];cut=cuts[key]
                    rows[name+"_"+key]=dict(locked_focused_threshold=cut,
                        groups={g:metrics(target["y"][mask],sc[mask],cut) for g,mask in groups.items()},
                        stratified={g:stratified(target,sc,mask) for g,mask in groups.items()})
    np.savez(cache/"held_scores.npz",**scores)
    put(results,dict(held_input_source="focused or native range-Doppler, one frozen model per arm/seed",
                     original_focused_teacher_reproduction_max_abs_error=repro,results=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["data","cache","thresholds","results"]:p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();main(a.data,a.cache,a.thresholds,a.results)
