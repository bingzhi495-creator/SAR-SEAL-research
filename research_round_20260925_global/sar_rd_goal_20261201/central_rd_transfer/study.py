"""Train identically sized paired SAR encoders under prespecified spatial supports."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata
import torch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "paired_semantic_space"
sys.path.insert(0, str(PRIOR))
import fit
from support import support, transform

ARMS = ("core160", "periphery", "corner160", "swapped_core")
MASK = {"core160": "center", "periphery": "outside", "corner160": "corner0"}


def view(x, arm):
    return transform(x, support()[MASK[arm]]) if arm in MASK else x


def rank_power(x):
    flat = x.reshape(len(x), -1)
    ranks = rankdata(flat, method="average", axis=1)
    return ((ranks - .5) * (2 / flat.shape[1]) - 1).astype("f4").reshape(x.shape)


def read_sources(data):
    natural = [fit.windows(day) for day in fit.TRAIN]
    physical = []
    for day, known in zip(fit.TRAIN, natural):
        with np.load(data / "foreground_pair_training/linear" / (day + ".npz")) as z:
            row = {k: z[k] for k in ("focused", "rd", "y")}
        for domain in ("focused", "rd"):
            assert np.isfinite(row[domain]).all() and (row[domain] > 0).all()
            assert np.array_equal(rank_power(row[domain]), known[domain])
        assert np.array_equal(row["y"], known["y"])
        physical.append(row)
    cats = lambda entries: {k: np.concatenate([v[k] for v in entries]) for k in entries[0]}
    y = cats(natural)["y"].astype("i8")
    assert len(y) == 377 and y.sum() == 208
    days = np.repeat(np.arange(len(natural)), [len(v["y"]) for v in natural])
    return cats(natural), cats(physical), y, days


def derange(days, seed):
    rng = np.random.default_rng([20261203, 160, seed])
    donor = np.arange(len(days))
    for day in np.unique(days):
        ids = rng.permutation(np.flatnonzero(days == day))
        donor[ids] = np.roll(ids, 1)
    assert np.all(donor != np.arange(len(days))) and np.array_equal(days, days[donor])
    assert np.array_equal(np.sort(donor), np.arange(len(days)))
    return donor


def load_model(data, arm, seed):
    ckpt = data / (PRIOR.name if arm == "paired" else HERE.name + "/" + arm) / f"paired_{seed}.pt"
    model = fit.Encoder()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval()


def train(data):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    observations, linear, y, days = read_sources(data)
    cache = data / HERE.name
    cache.mkdir(parents=True, exist_ok=True)
    output = {}
    for seed in fit.SEEDS:
        batches, valid, maps = fit.schedule(y, days, seed)
        donor = derange(days, seed)
        exposures = np.concatenate([i for i, _ in batches])
        output[seed] = dict(unique=len(np.unique(exposures)), presentations=len(exposures),
                            paired_presentations=int(valid[exposures].sum()),
                            donor_different_label_unique=int((y != y[donor]).sum()),
                            donor_different_label_exposures=int((y[exposures] != y[donor[exposures]]).sum()),
                            losses={})
        for arm in ARMS:
            tensors = {}
            for domain in ("focused", "rd"):
                if arm == "swapped_core":
                    power = linear[domain].copy()
                    power[:, 12:20, 12:20] = linear[domain][donor, 12:20, 12:20]
                    x = rank_power(power)
                else:
                    x = view(observations[domain], arm)
                    m = support()[MASK[arm]]
                    assert np.all(x[:, ~m] == 0)
                    assert np.array_equal(x, view(rank_power(linear[domain]), arm))
                tensors[domain] = torch.from_numpy(x).unsqueeze(1)
            folder = cache / arm
            folder.mkdir(exist_ok=True)
            _, losses = fit.train(tensors, torch.from_numpy(y).float(), seed, "paired", batches,
                                  valid, maps, folder)
            output[seed]["losses"][arm] = losses
            print(seed, arm, flush=True)
    fit.save(HERE / "training.json", dict(source_dates=fit.TRAIN, ship=208, explicit_nonship=169,
             natural_rank_values_exact_per_domain=377*32*32, unique_pairs=376, steps_per_seed=128,
             parameters=sum(v.numel() for v in fit.Encoder().parameters()), by_seed=output,
             mask_visible_cells={k:int(support()[v].sum()) for k,v in MASK.items()}))


def windows(data):
    assert (HERE / "thresholds.json").is_file()
    torch.set_num_threads(2)
    old = __import__("json").loads((PRIOR / "window_results.json").read_bytes())
    known = {d: fit.windows(d) for d in fit.CHECK}
    out = {}
    for arm in ("paired", *ARMS):
        by_seed = {}
        scores = {d: {"focused": [], "rd": []} for d in known}
        for seed in fit.SEEDS:
            model = load_model(data, arm, seed)
            by_seed[seed] = {}
            for day, obs in known.items():
                p, emb = {}, {}
                for dom in ("focused", "rd"):
                    p[dom], emb[dom] = fit.encode(model, view(obs[dom], arm))
                    scores[day][dom].append(p[dom])
                record = {dom: fit.assess(obs["y"], p[dom]) for dom in p}
                record["within_class"] = fit.retrieve(emb["rd"] @ emb["focused"].T, obs["y"], True)
                if arm == "paired":
                    prior = old["seeds"][str(seed)]["paired"]["by_day"][day]
                    assert prior["classification"] == record["rd"] and prior["within_class"] == record["within_class"]
                by_seed[seed][day] = record
        ensemble = {}
        for tag, days in {**{d:(d,) for d in known}, "later_three":fit.CHECK[-3:],
                          "aug_sep":fit.CHECK[-2:]}.items():
            truth = np.concatenate([known[d]["y"] for d in days])
            ensemble[tag] = {dom: fit.assess(truth, np.concatenate([np.mean(scores[d][dom], axis=0)
                                  for d in days])) for dom in ("focused", "rd")}
        out[arm] = dict(by_seed=by_seed, ensemble=ensemble)
    fit.save(HERE / "window_results.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "windows"))
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    (train if args.stage == "train" else windows)(args.data)
