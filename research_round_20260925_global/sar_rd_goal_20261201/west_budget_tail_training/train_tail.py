"""Optimize a signed residual with an explicit recall and false-tail boundary."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"west_complete_rd_fallback"))
import bridge

model = bridge.model
ARMS = ("average", "hard_known", "budget_known", "budget_weak")
BOUND = 1.75
RECALL = .80
TARGET_EXTRA = 3
TEMP = .15
WEAK_SKIP = 19
WEAK_WIDTH = 5
PENALTY = .08


def supervised_edges(positive, negative):
    """Return worst retained score and strongest excess negative."""
    pos_k = math.ceil(RECALL * len(positive))
    return (torch.topk(positive, pos_k).values[-1],
            torch.topk(negative, TARGET_EXTRA + 1).values[-1])


def weak_tail(values, cutoff):
    """A score distribution cost with a fixed upper exception allowance."""
    chosen = torch.topk(values, WEAK_SKIP+WEAK_WIDTH).values[WEAK_SKIP:]
    return F.softplus((chosen-cutoff+.05)/TEMP).mean()


def loss(score, residual, base, role, cutoff, arm):
    ship, nonship, uncertain = (role == n for n in (1, 0, 2))
    keep = ship & (base >= cutoff)
    assert keep.any()
    p, n, u = score[ship], score[nonship], score[uncertain]
    anchor = F.softplus((cutoff+.05-score[keep])/TEMP).mean()
    if arm == "average":
        expected = (anchor+F.softplus((n-cutoff+.05)/TEMP).mean())/2
    elif arm == "hard_known":
        hard = torch.topk(n, 9).values
        expected = .85 * F.softplus((hard[:,None]-p[None,:]+.10)/TEMP).mean() + .15*anchor
    else:
        lower, upper = supervised_edges(p, n)
        expected = (F.softplus((cutoff+.05-lower)/TEMP)
                    + F.softplus((upper-cutoff+.05)/TEMP))/2
        if arm == "budget_weak":
            expected = expected + .25*weak_tail(u, cutoff)
    remain = torch.stack([residual[each].square().mean() for each in (ship, nonship, uncertain)]).mean()
    return expected + PENALTY*remain


def train_rows(data):
    all_rows, tags, report = [], [], {}
    for day in model.prior.EARLY:
        seen, roles, weak, provenance = model.prior.samples(day, data)
        with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz", allow_pickle=False) as x:
            bank = x["features"][:, :24].astype("f8")
            mapping = {item.tobytes(): i for i,item in enumerate(bank)}
            assert len(mapping) == len(bank)
            y = np.vstack((seen,weak["high"]))
            ix = np.array([mapping[v.tobytes()] for v in y])
            assert len(ix) == len(np.unique(ix))
            base = x["calls"][ix,0]
        kind = np.r_[roles.astype(int), np.full(len(weak["high"]), 2)]
        all_rows.append(np.column_stack((base, y)))
        tags.append(kind)
        report[day] = dict(retained_roles=Counter(kind.tolist()),
            weak_selection=provenance["selected"]["high"])
    y = np.concatenate(tags)
    assert Counter(y.tolist()) == {0:68,1:122,2:190}
    return np.vstack(all_rows).astype("f4"), y, report


def fit(x, base, role, cutoff, arm, seed):
    torch.manual_seed(seed)
    layers = nn.Sequential(nn.Linear(25,16), nn.Tanh(), nn.Linear(16,1))
    nn.init.zeros_(layers[2].weight)
    nn.init.zeros_(layers[2].bias)
    opt = torch.optim.AdamW(layers.parameters(), lr=.010, weight_decay=.03)
    trail = []
    for _ in range(model.UPDATES):
        opt.zero_grad()
        residual = BOUND*torch.tanh(layers(x).flatten())
        obj = loss(base+residual, residual, base, role, cutoff, arm)
        obj.backward()
        opt.step()
        trail.append(float(obj.detach()))
    assert np.isfinite(trail).all() and trail[-1] < trail[0]
    saved = {f"layer{i}_{k}": v.detach().numpy()
             for i, module in enumerate((layers[0],layers[2])) for k,v in module.named_parameters()}
    with torch.inference_mode():
        residual = BOUND*torch.tanh(layers(x).flatten())
        score = base+residual
        pos, neg = supervised_edges(score[role==1], score[role==0])
    passed = score >= cutoff
    return saved, dict(initial=trail[0], final_update_loss=trail[-1],
        parameters=sum(v.numel() for v in layers.parameters()),
        training_crossed_cutoff={str(k): int((passed & (role==k)).sum()) for k in (1,0,2)},
        lowest_retained_ship_score=float(pos), highest_excess_explicit_nonship_score=float(neg))


def calibrate_heads(data, cutoff):
    raw, labels, report = train_rows(data)
    center, scale = raw.mean(axis=0), np.maximum(raw.std(axis=0), .1)
    x = torch.from_numpy(model.standardize(raw,center,scale))
    starting = torch.from_numpy(raw[:,0].copy())
    roles = torch.from_numpy(labels)
    saved = dict(center=center,scale=scale)
    diagnostics = {}
    for arm in ARMS:
        diagnostics[arm] = {}
        for seed in model.SEEDS:
            state, run = fit(x, starting, roles, cutoff, arm, seed)
            diagnostics[arm][str(seed)] = run
            saved.update({f"{arm}_{seed}_{name}": v for name,v in state.items()})
    np.savez(data/HERE.name/"weights.npz", **saved)
    model.prior.put("training.json", dict(earlier_data=report, training_shapes=list(raw.shape),
        starting_roles_above_old_cutoff={str(k):int(((labels==k)&(raw[:,0]>=cutoff)).sum()) for k in (1,0,2)},
        architectures=diagnostics, seeds=model.SEEDS, updates=model.UPDATES, cutoff=cutoff,
        bounded_residual=(-BOUND,BOUND), temperature=TEMP, weak_exempt=WEAK_SKIP, weak_next=WEAK_WIDTH,
        training_budget_is_surrogate=True, confirmed_nonship_boundary=TARGET_EXTRA+1))


def replay(data, day):
    cache = data/HERE.name
    source = data/model.prior.prior.HERE.name/f"{day}_features.npz"
    stats = {}
    with (np.load(source,allow_pickle=False) as v,
          np.load(cache/"weights.npz",allow_pickle=False) as w):
        for scope in (("full",) if day in model.prior.EARLY else ("full","sub")):
            calls = model.original(day,data,scope)
            r = np.column_stack((calls[:,0],v[scope+"_features"][:,:24])).astype("f4")
            assert len(r) == len(calls)
            x = model.standardize(r,w["center"],w["scale"])
            scores = {"ordinary":calls}
            stats[scope] = {}
            for arm in ARMS:
                changes = np.mean([BOUND*np.tanh(model.predict(x,w,arm,seed))
                                   for seed in model.SEEDS],axis=0)
                assert np.isfinite(changes).all() and np.all(abs(changes)<=BOUND)
                final = calls[:,0]+changes
                order = np.argsort(-final,kind="stable")
                scores[arm] = np.column_stack((final[order],calls[order,1:]))
                np.testing.assert_array_equal(scores[arm][np.argsort(order),1:],calls[:,1:])
                stats[scope][arm] = dict(residual_min=float(changes.min()),residual_max=float(changes.max()))
            suffix = "_sub" if scope == "sub" else ""
            np.savez_compressed(cache/f"{day}{suffix}_calls.npz", **scores)
    previous = model.prior.get(HERE.parent/"candidate_background_control"/f"scan_{day}.json")
    model.prior.put(f"scan_{day}.json",dict(previous,fixed_candidate_residuals=stats))


def run(stage,data):
    (data/HERE.name).mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model.prior.HERE = model.SCORE.HERE = bridge.HERE = HERE
    cutoff = model.prior.get(HERE.parent/"dense_polar_channels"/"thresholds.json")["locks"]["aligned"]["cal_recall80"]
    if stage == "calibrate":
        calibrate_heads(data,cutoff)
        for day in model.prior.EARLY:
            replay(data,day)
        model.SCORE.calibrate(data)
        return
    lock = HERE/"thresholds.json"
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    assert model.prior.get(lock)["ships"] == 88
    for day in model.prior.LATER:
        replay(data,day)
    model.SCORE.evaluate(data)
    bridge.common_threshold(data,cutoff)
    assert digest == hashlib.sha256(lock.read_bytes()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("calibrate","evaluate"))
    cli.add_argument("data",type=Path)
    args = cli.parse_args()
    run(args.stage,args.data)

