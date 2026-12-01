"""Fit external archive-only focused-image classifiers and test frozen scores on paired candidates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "gfw_candidate_transfer"))
from source import Net, cut, metrics, predict

DATES = ("20200719", "20200724", "20200824", "20200910")
SEEDS = (11,29,47)


def assemble(cache):
    rows = json.loads((HERE / "admission.json").read_text())
    sets = {"train": [], "holdout": []}
    for i, row in enumerate(rows):
        with np.load(cache / row["slc"] / "windows.npz",allow_pickle=False) as d:
            if len(d["x"]) != sum(row["valid_counts"].values()):
                raise ValueError("Source image admission mismatch")
            sets["holdout" if row["source_holdout"] else "train"].append(
                (d["x"],d["y"],np.full(len(d["y"]),i),d["ll"]))
    if {r["date"] for r in rows if r["source_holdout"]} & {r["date"] for r in rows if not r["source_holdout"]}:
        raise ValueError("A source date appears on both sides")
    return {k:tuple(np.concatenate(parts) for parts in zip(*group)) for k,group in sets.items()}


def fit(x, true_labels, scenes, seed, control):
    labels = true_labels.copy()
    if control:
        rng_shuffle = np.random.default_rng(seed+100)
        for s in np.unique(scenes):
            ix = np.flatnonzero(scenes==s)
            labels[ix] = labels[rng_shuffle.permutation(ix)]
    positive,negative = np.flatnonzero(labels),np.flatnonzero(labels==0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    losses = []
    for _ in range(192):
        chosen = rng.permutation(np.r_[rng.choice(positive,16),rng.choice(negative,16)])
        aug = int(rng.integers(8))
        a = np.rot90(x[chosen],aug%4,axes=(-2,-1))
        if aug >= 4:
            a = a[...,::-1]
        inp = torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(1)
        opt.zero_grad()
        err = nn.functional.binary_cross_entropy_with_logits(net(inp),torch.from_numpy(labels[chosen]).float())
        err.backward()
        opt.step()
        losses.append(err.item())
    return net.eval(), dict(first_16_bce=float(np.mean(losses[:16])),last_16_bce=float(np.mean(losses[-16:])),
                            labels_changed=int(np.count_nonzero(labels!=true_labels)))


def metric(y, scores, thresh):
    result = metrics(y,scores,thresh)
    selected = scores >= thresh
    return dict(**result,tp=int(np.sum(selected & (y==1))),fp=int(np.sum(selected & (y==0))),
                fn=int(np.sum(~selected & (y==1))),tn=int(np.sum(~selected & (y==0))))


def measure(labels, prediction, groups):
    threshold = cut(labels["source"],prediction["source"])
    out = {k:metric(y,prediction[k],threshold) for k,y in labels.items()}
    out["per_source_holdout_product"] = {str(i):metric(labels["source"][groups==i],prediction["source"][groups==i],threshold)
                                         for i in np.unique(groups)}
    for domain in ("rd","focused"):
        keys = [d+"_"+domain for d in DATES[1:]]
        out["later_three_"+domain] = metric(np.concatenate([labels[k] for k in keys]),
                                            np.concatenate([prediction[k] for k in keys]),threshold)
    return out


def run(cache):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parts = assemble(cache)
    x,y,scenes,_ = parts["train"]
    held,labels,groups,_ = parts["holdout"]
    arrays,truth = {"source":held}, {"source":labels}
    for date in DATES:
        with np.load(ROOT / "gfw_candidate_transfer/private" / (date+".npz"),allow_pickle=False) as d:
            for domain in ("focused","rd"):
                arrays[date+"_"+domain] = d[domain]
                truth[date+"_"+domain] = d["y"]
    gfw = Net()
    gfw.load_state_dict(torch.load(ROOT / "gfw_candidate_transfer/private/model.pt",weights_only=True,map_location="cpu"))
    results = {"source_train_ship":int(y.sum()),"source_train_nonship":int(len(y)-y.sum()),
               "mean_scores":{}, "by_seed":{}, "advance_conditions":[]}
    gfw_scores = {k:predict(gfw,a) for k,a in arrays.items()}
    results["mean_scores"]["gfw"] = measure(truth,gfw_scores,groups)
    np.savez_compressed(cache/"scores_gfw.npz",**gfw_scores)
    prior = json.loads((ROOT / "gfw_candidate_transfer/target.json").read_text())
    assert abs(results["mean_scores"]["gfw"]["later_three_rd"]["auroc"] -
               prior["results"]["later_three"]["rd"]["july06_cut"]["auroc"]) < 1e-12
    for mode in ("labelled","permuted"):
        predictions = []
        for seed in SEEDS:
            net, loss = fit(x,y,scenes,seed,mode=="permuted")
            raw = {k:predict(net,a) for k,a in arrays.items()}
            predictions.append(raw)
            results["by_seed"][f"{mode}_{seed}"] = dict(training=loss,measures=measure(truth,raw,groups))
            torch.save(net.state_dict(),cache/f"model_{mode}_{seed}.pt")
        average = {k:np.mean([d[k] for d in predictions],axis=0) for k in arrays}
        np.savez_compressed(cache/("scores_"+mode+".npz"),**average)
        results["mean_scores"][mode] = measure(truth,average,groups)
        print("fitted",mode,flush=True)
    for mode,out in results["mean_scores"].items():
        if (all(out[date+"_rd"]["auroc"]>.60 for date in DATES) and out["later_three_rd"]["auroc"]>=.75
            and out["later_three_rd"]["auroc"]>prior["results"]["later_three"]["original"]["july06_cut"]["auroc"]):
            results["advance_conditions"].append(mode)
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=HERE/"private")
    run(parser.parse_args().cache)
