"""Independent reconstruction of inputs and aggregation from the 36 saved model states."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MARINE = HERE.parent
sys.path.insert(0,str(MARINE.parent/"gfw_candidate_transfer"))
from source import Net


def reconstruct(cache, number):
    refs = json.loads((MARINE/"private"/f"public_sea_box_{number}.json").read_text(encoding="utf8"))
    groups = []
    for file in sorted(cache.glob(f"{number}_*_*.npz")):
        frame_key = file.stem.split("_")[1]
        r,c = np.mean(refs[frame_key]["boxes"],axis=0).astype(int)
        with np.load(file,allow_pickle=False) as saved:
            image = saved["rd"]
        rr = np.arange(32)+np.clip(r-16,0,32)
        available = image.max(axis=0)>0
        windows=[]
        for offset in (0,-128,-64,64,128):
            cc=np.arange(-16,16)+c+offset
            if cc.min()<0 or cc.max()>=len(available) or not np.all(available[cc]):
                if offset==0:
                    break
                continue
            values=image[np.ix_(rr,cc)]
            _,inverse,count=np.unique(values.ravel(),return_inverse=True,return_counts=True)
            # Empirical mid-distribution, equivalent to mean-rank handling of ties.
            lookup=2*(np.cumsum(count)-count/2)/values.size-1
            windows.append(lookup[inverse].reshape(values.shape))
        if len(windows)>1:
            groups.append(np.stack(windows))
    return groups


def audit(raw,groups,record):
    start=0
    wins,gaps=[],[]
    first=0
    for group in groups:
        values=raw[start:start+len(group)]
        start+=len(group)
        delta=values[0]-values[1:]
        wins.append(float(.5+.5*np.mean(np.sign(delta))))
        gaps.append(float(np.median(delta)))
        first+=bool(np.all(delta>0))
    if start!=len(raw):
        raise ValueError("Frame groups do not exhaust the arrays")
    gap=np.array(gaps)
    assert record["strictly_above_all_controls"]==first
    assert record["above_control_median"]==np.count_nonzero(gap>0)
    assert record["below_control_median"]==np.count_nonzero(gap<0)
    diff=abs(record["frame_equal_pair_concordance"]-np.mean(wins))
    if diff>1e-7:
        raise ValueError("Rank concordance disagrees")
    return diff


def main(cache,checkpoint):
    torch.set_num_threads(2)
    recorded=json.loads((HERE/"results.json").read_text(encoding="utf8"))
    individual,combined,maximum=0,0,0.
    counts={}
    for j,name in enumerate(("early","late")):
        groups=reconstruct(cache,j)
        counts[name]={"frames":len(groups),"controls":sum(len(x)-1 for x in groups)}
        tag=("late_to_early","early_to_late")[j]
        expected=recorded["directions"][tag]
        assert counts[name]["frames"]==expected["held_frames"] and counts[name]["controls"]==expected["held_same_frame_controls"]
        x=torch.tensor(np.concatenate(groups),dtype=torch.float32)[:,None]
        for budget,cell in expected["budgets"].items():
            for mode,ensemble in cell["initializations"].items():
                prob=[]
                for seed,entry in ensemble["seeds"].items():
                    model=Net().eval()
                    model.load_state_dict(torch.load(checkpoint/f"{tag}_{budget}_{mode}_{seed}.pt",map_location="cpu",weights_only=True))
                    with torch.no_grad():
                        score=torch.sigmoid(model(x)).numpy()
                    maximum=max(maximum,audit(score,groups,entry["held"]))
                    prob.append(score)
                    individual+=1
                maximum=max(maximum,audit(np.stack(prob).mean(axis=0),groups,ensemble["mean_probability"]))
                combined+=1
    assert individual==36 and combined==12
    verified=dict(heldout_inputs_reconstructed_independently=counts,individual_checkpoints_rescored=individual,
                  averaged_probability_groups_rescored=combined,maximum_pair_concordance_discrepancy=float(maximum),
                  strict_first_and_above_below_median_counts_match=True)
    (HERE/"verification.json").write_text(json.dumps(verified,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=MARINE/"private/appearance_frames")
    parser.add_argument("--checkpoints",type=Path,default=MARINE/"private/window_adaptation")
    args=parser.parse_args()
    main(args.cache,args.checkpoints)
