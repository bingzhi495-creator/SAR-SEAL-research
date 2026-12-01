"""Project the frozen teachers/students into identical four-date retrospective search domains."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from train import ARMS, HERE, source


def reduce_peaks(chunks):
    outputs = {}
    for key, parts in chunks.items():
        points = [("sea",float(a),0,0,int(r),int(c),c*20.,r*20.) for a,r,c in np.concatenate(parts)]
        outputs[key] = np.array([(v[1], v[4], v[5]) for v in source.suppress(points)]).reshape(-1, 3)
    return outputs


def predict(data, day):
    source.adapt.gpu_setup()
    cache = data / HERE.name
    early = day in source.EARLY
    if not early and not (HERE / "thresholds.json").is_file():
        raise RuntimeError("Lock the July thresholds before later evaluation.")
    basetiles = data / "dense_polar_channels" / day
    original = data / ("ossdd_dense_detector" if early else "dense_later_replay") / day
    submask = None if early else np.load(data / "multidate_dense_control" / f"{day}_domain.npz")
    models = {}
    for arm in ARMS:
        models[arm] = []
        for seed in source.SEEDS:
            single, dual = source.init_model(data, "position", seed, torch)
            net = single if arm == "focused_teacher" else dual
            net.load_state_dict(torch.load(cache / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True))
            models[arm].append(net.cuda().eval())
    full, external = defaultdict(list), defaultdict(list)
    cells = isolated = 0
    for name in source.get(basetiles / "grid.json")["files"]:
        with np.load(basetiles / name) as z, np.load(original / name) as foc, torch.inference_mode():
            ro, co = z["offset"]
            sr, sc, h, w = z["core"]
            row, col = ro+sr, co+sc
            if early and source.split(day, row, col) != "cal":
                continue
            valid = z["domain"]
            for key in ("core", "offset", "domain"):
                assert np.array_equal(z[key], foc[key])
            assert np.array_equal(z["vh"], foc["rd"])
            core = np.s_[sr:sr+h, sc:sc+w]
            mask = np.zeros_like(valid)
            rr, cc = np.ogrid[row:row+h, col:col+w]
            mask[core] = valid[core] & (source.adapt.inside(rr, cc) if early else True)
            cells += int(mask.sum())
            if submask is not None:
                subset = np.zeros_like(mask)
                subset[core] = submask[name[:-4]]
                assert not (subset & ~mask).any()
                isolated += int(subset.sum())
            rd = torch.from_numpy(np.stack([z["vh"], z["vv"]])[None]).cuda()
            focused = torch.from_numpy(foc["focused"][None, None]).cuda()
            for arm, nets in models.items():
                x = focused if arm == "focused_teacher" else rd
                values = torch.stack([model(x) for model in nets]).mean(0)[0, 0].cpu().numpy()
                r, c = source.peak_indices(values, valid)
                r, c = r[mask[r, c]], c[mask[r, c]]
                peaks = np.column_stack([values[r,c], r+ro, c+co])
                full[arm].append(peaks)
                if submask is not None:
                    external[arm].append(peaks[subset[r, c]])
    selected = reduce_peaks(full)
    with np.load(data / "dense_polar_channels" / f"{day}_calls.npz") as archived:
        assert np.array_equal(selected["ordinary"], archived["aligned"])
    np.savez_compressed(cache / f"{day}_calls.npz", **selected)
    if submask is not None:
        submask.close()
        np.savez_compressed(cache / f"{day}_sub_calls.npz", **reduce_peaks(external))
    source.put(HERE / f"scan_{day}.json", dict(cells=cells, area_km2=cells*.0004,
               isolated_cells=None if early else isolated, isolated_area_km2=None if early else isolated*.0004,
               candidates={k:len(v) for k,v in selected.items()}, all_ordinary_candidates_exact=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("days", choices=(*source.EARLY, *source.LATER), nargs="+")
    a = p.parse_args()
    for day in a.days:
        predict(a.data, day)
