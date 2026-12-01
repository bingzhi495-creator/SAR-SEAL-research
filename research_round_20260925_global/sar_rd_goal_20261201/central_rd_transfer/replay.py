"""Re-rank every original blind candidate; preserve unsupported-window fallback."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from study import ARMS, HERE, PRIOR, fit, load_model, view
import sea

MODELS = ("baseline", "paired", *ARMS)


def apply(data, day):
    cache = data / HERE.name
    with np.load(data / "focused_identity_full_sea" / f"{day}_vh_rank.npz") as z:
        coords, valid, x = z["coords"], z["valid"], z["rank"]
    lookup = {tuple(c): i for i,c in enumerate(coords)}
    assert len(lookup) == len(coords) and x.shape == (int(valid.sum()),32,32)
    prob = {}
    for arm in MODELS[1:]:
        px = view(x, arm)
        three = [fit.encode(load_model(data, arm, seed), px)[0] for seed in fit.SEEDS]
        q = np.full(len(coords), np.nan)
        q[valid] = np.mean(three, axis=0)
        assert np.all((q[valid] > 0) & (q[valid] < 1))
        prob[arm] = q
    counts = {}
    for bank in (("full", "external") if day in sea.LATER else ("full",)):
        with np.load(data / PRIOR.name / f"{day}_{bank}.npz") as old:
            base, loc, has, paired = [old[k] for k in ("baseline", "coords", "complete", "paired")]
        ids = np.array([lookup[tuple(c)] for c in loc])
        assert np.array_equal(coords[ids], loc) and np.array_equal(valid[ids], has)
        log_base = -np.logaddexp(0., -base)
        fields = dict(coords=loc, complete=has, baseline=base)
        for arm, q in prob.items():
            s = log_base.copy()
            s[has] += .25 * np.log(2*q[ids[has]])
            assert np.array_equal(s[~has], log_base[~has])
            if arm == "paired":
                assert np.array_equal(s, paired)
            fields[arm] = s
        np.savez_compressed(cache/f"{day}_{bank}.npz", **fields)
        counts[bank] = dict(all=len(loc), complete=int(has.sum()), fallback=int((~has).sum()))
    print(day, counts, flush=True)
    return counts


def run(data, stage):
    torch.set_num_threads(2)
    sea.scan.geolibs()
    assert (HERE / "training.json").is_file()
    if stage == "late":
        assert (HERE/"thresholds.json").is_file()
    days = sea.EARLY if stage == "july" else sea.LATER
    counts = {d:apply(data,d) for d in days}
    with patch.multiple(sea, HERE=HERE, MODELS=MODELS):
        (sea.calibrate if stage == "july" else sea.evaluate)(data)
    filename = "thresholds.json" if stage == "july" else "sea_results.json"
    old, new = [json.loads((p/filename).read_bytes()) for p in (PRIOR,HERE)]
    if stage == "july":
        assert all(old[k] == new[k] for k in ("dates","ships","area_km2"))
        assert all(old["locks"][a] == new["locks"][a] for a in MODELS[:2])
    else:
        pairs = [(old["pooled"],new["pooled"])]
        pairs += [(old["by_date"][d],new["by_date"][d]) for d in days]
        for a, b in pairs:
            for scope,v in a.items():
                assert v["ships"] == b[scope]["ships"] and v["area_km2"] == b[scope]["area_km2"]
                for arm in MODELS[:2]:
                    assert v["models"][arm] == b[scope]["models"][arm]
    fit.save(HERE / f"coverage_{stage}.json", dict(by_date=counts, original_scores_reproduced=True,
             historical_paired_scores_reproduced_exact=True, every_candidate_retained=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("july","late"));p.add_argument("data",type=Path)
    args = p.parse_args()
    run(args.data,args.stage)
