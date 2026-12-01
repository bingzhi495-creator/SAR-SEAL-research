"""Equal-budget adaptation on reference-centred windows from two public SeaBoat sequences."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
MARINE = HERE.parent
sys.path.insert(0,str(MARINE/"appearance_probe"))
from evaluate import Net, make_windows, paired, parse_boxes, predict

SEEDS = (11,29,47)
STARTS = ("labelled","permuted","random")


def read_series(cache, number):
    records = json.loads((MARINE/"private"/f"public_sea_box_{number}.json").read_text(encoding="utf8"))
    ids = sorted(records,key=int)
    boxes = parse_boxes(json.dumps(records),ids)
    files = sorted(cache.glob(f"{number}_*_*.npz"))
    by_id = {file.stem.split("_")[1]:file for file in files}
    selected = np.floor(np.linspace(0,len(ids)-1,20)+.5).astype(int)
    if len(by_id)!=20 or set(by_id)!={ids[i] for i in selected}:
        raise ValueError("Use only the previously admitted public SeaBoat frames")
    xs, stats = [], []
    for i in selected:
        with np.load(by_id[ids[i]],allow_pickle=False) as z:
            result, _, _ = make_windows(z["rd"],boxes[i])
        if result is not None:
            x, amplitudes = result
            xs.append(x)
            stats.append(amplitudes)
    return xs,stats


def even_subset(total, budget):
    chosen = [0,total-1]
    while len(chosen)<budget:
        separation = np.abs(np.arange(total)[:,None]-np.asarray(chosen)[None,:]).min(axis=1)
        chosen.append(int(separation.argmax()))
    return sorted(chosen)


def pair_schedule(groups, indexes, seed):
    rng = np.random.default_rng(seed)
    steps = []
    for _ in range(64):
        choices = rng.choice(indexes,size=4,replace=True)
        negative = [int(rng.integers(1,len(groups[int(i)]))) for i in choices]
        steps.append(np.column_stack([choices,negative]))
    return np.stack(steps)


def initialize(mode, seed, weights):
    torch.manual_seed(seed)
    model = Net()
    if mode!="random":
        model.load_state_dict(torch.load(weights/f"model_{mode}_{seed}.pt",weights_only=True,map_location="cpu"))
    return model


def fit(model, xs, schedule):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    losses = []
    for step in schedule:
        boats = np.stack([xs[i][0] for i,j in step])
        controls = np.stack([xs[i][j] for i,j in step])
        batch = torch.from_numpy(np.concatenate([boats,controls]))[:,None]
        optimizer.zero_grad()
        boat,control = model(batch).chunk(2)
        loss = F.softplus(control-boat).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return dict(first_8_pair_loss=float(np.mean(losses[:8])),last_8_pair_loss=float(np.mean(losses[-8:])))


def group_metric(raw, groups):
    return paired(np.split(raw,np.cumsum([len(x) for x in groups])[:-1]))


def baselines(groups, amplitudes, weights, prior):
    x = np.concatenate(groups)
    scores = {}
    for mode in ("labelled","permuted"):
        raw = np.mean([predict(initialize(mode,s,weights),x) for s in SEEDS],axis=0)
        scores[mode] = group_metric(raw,groups)
    for i,key in enumerate(("central_peak_amplitude_minus_background_median","central_mean_squared_amplitude_minus_background_median_power")):
        scores[key] = paired([v[:,i] for v in amplitudes])
    for key,out in scores.items():
        for name,val in out.items():
            if not np.isclose(val,prior[key][name],rtol=0,atol=1e-7):
                raise AssertionError("Previously published frozen controls do not match")
    return scores


def run(weights, cache, checkpoints):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    checkpoints.mkdir(parents=True,exist_ok=True)
    series = {name:read_series(cache,i) for i,name in enumerate(("early","late"))}
    prior = json.loads((MARINE/"appearance_probe/results.json").read_text(encoding="utf8"))
    output = dict(steps=64,batch_pairs=4,seeds=SEEDS,optimizer="AdamW lr .001 weight_decay .0001",
                  loss="mean softplus(other - labelled)",source_only_eval={},directions={})
    for name,(groups,amplitudes) in series.items():
        output["source_only_eval"][name] = baselines(groups,amplitudes,weights,prior[name]["measures"])
    for fit_name,test_name in (("early","late"),("late","early")):
        fit_groups = series[fit_name][0]
        test_groups = series[test_name][0]
        test_x = np.concatenate(test_groups)
        tag = fit_name+"_to_"+test_name
        direction = dict(held_frames=len(test_groups),held_same_frame_controls=sum(len(x)-1 for x in test_groups),budgets={})
        for budget in (4,12):
            selected = even_subset(len(fit_groups),budget)
            schedules = {s:pair_schedule(fit_groups,selected,s) for s in SEEDS}
            cell = dict(annotated_training_frames=budget,
                        distinct_available_training_control_windows=sum(len(fit_groups[i])-1 for i in selected),
                        total_frame_control_training_draws_per_run=256,initializations={})
            for mode in STARTS:
                scores, runs = [], {}
                for s in SEEDS:
                    model = initialize(mode,s,weights)
                    batch_schedule = schedules[s]
                    train_stat = fit(model,fit_groups,batch_schedule)
                    raw = predict(model,test_x)
                    scores.append(raw)
                    torch.save(model.state_dict(),checkpoints/f"{tag}_{budget}_{mode}_{s}.pt")
                    runs[str(s)] = dict(training=train_stat,held=group_metric(raw,test_groups))
                cell["initializations"][mode] = dict(mean_probability=group_metric(np.mean(scores,axis=0),test_groups),
                                                    seeds=runs)
            direction["budgets"][str(budget)] = cell
        output["directions"][tag] = direction
    output["protocol_sha256"] = sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    (HERE/"results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=MARINE/"private/appearance_frames")
    parser.add_argument("--checkpoints",type=Path,default=MARINE/"private/window_adaptation")
    args = parser.parse_args()
    run(args.weights,args.cache,args.checkpoints)
