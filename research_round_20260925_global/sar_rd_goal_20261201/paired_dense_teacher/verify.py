"""Recompute sampled detector outputs on CPU and sum all frozen working points by date."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from train import ARMS, HERE, source


def verify(data):
    torch.set_num_threads(1)
    cache = data / HERE.name
    nets = {}
    for a in ARMS:
        nets[a] = []
        for seed in source.SEEDS:
            one,two = source.init_model(data,"position",seed,torch)
            net = one if a=="focused_teacher" else two
            net.load_state_dict(torch.load(cache / f"{a}_{seed}.pt", weights_only=True, map_location="cpu"))
            nets[a].append(net.eval())
    checks, errors = Counter(), {}
    for day in (*source.EARLY, *source.LATER):
        by_arm = {}
        with np.load(cache / f"{day}_calls.npz") as calls:
            for arm in ARMS:
                underlying = ("ossdd_dense_detector" if day in source.EARLY else "dense_later_replay"
                              ) if arm=="focused_teacher" else "dense_polar_channels"
                channels = ("focused",) if arm=="focused_teacher" else ("vh","vv")
                fields, values = [], []
                for idx in np.linspace(0,len(calls[arm])-1,19,dtype=int):
                    score,row,col = calls[arm][idx]
                    row,col = int(row),int(col)
                    name = source.adapt.tile_name(row,col)
                    with np.load(data / underlying / day / name) as z:
                        r,c = (row,col)-z["offset"]
                        assert z["domain"][r,c]
                        fields.append(np.stack([np.pad(z[k],8)[r:r+17,c:c+17] for k in channels]))
                    values.append(score)
                with torch.inference_mode():
                    x = torch.from_numpy(np.stack(fields))
                    cpu = torch.stack([net(x)[:,0,8,8] for net in nets[arm]]).mean(0).numpy()
                deviation = float(np.max(np.abs(cpu-values)))
                assert deviation < 5e-5, (day,arm,deviation)
                checks["sampled_cpu_reconstructions"] += len(values)
                by_arm[arm] = deviation
        errors[day] = by_arm
    later = [source.get(HERE/f"scores_{day}.json") for day in source.LATER]
    pooled = source.get(HERE/"pooled.json")
    for scope,result in pooled.items():
        assert result["ships"]==sum(item[scope]["roles"]["ship"] for item in later)
        assert abs(result["area_km2"]-sum(item[scope]["area_km2"] for item in later))<1e-8
        for arm,model in result["models"].items():
            for k,value in model["locked"].items():
                per_day = [item[scope]["models"][arm]["locked"][k] for item in later]
                if value is None:
                    assert all(v is None for v in per_day)
                else:
                    counts = Counter()
                    for v in per_day:
                        counts.update(v["breakdown"])
                    assert counts == value["breakdown"]
                    assert value["tp"]==counts["tp"]
                    assert value["fp"]==sum(counts[x] for x in ("unmatched","explicit_nonship","duplicate"))
                checks["frozen_points_checked_across_dates"] += 1
    source.put(HERE/"verification.json",dict(checks=checks, max_cpu_logit_difference=errors,
        formal_confirmation_scored=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    verify(p.parse_args().data)
