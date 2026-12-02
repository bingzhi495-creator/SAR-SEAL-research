"""Evaluate continuous RD heatmap background tails at fixed candidates."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
STRIDE = 10
RINGS = ((6, 18), (18, 36))
COVERAGE = .15


def tile_counts(heat, valid, top, left, levels):
    rows, cols = np.nonzero(valid)
    values = heat[rows, cols]
    assert np.isfinite(values).all()
    pair = np.column_stack(((rows + top) // STRIDE, (cols + left) // STRIDE))
    bins, inverse = np.unique(pair, axis=0, return_inverse=True)
    counts = [np.bincount(inverse, minlength=len(bins))]
    counts.extend(np.bincount(inverse[values >= level], minlength=len(bins)) for level in levels)
    return bins, np.column_stack(counts)


def ring_statistics(plane, centers, rings=RINGS):
    out, ideal = [], []
    for low, high in rings:
        y, x = np.ogrid[-high:high + 1, -high:high + 1]
        squared = x*x + y*y
        ring = (squared > low**2) & (squared <= high**2)
        summed = np.stack([fftconvolve(layer, ring, mode="same") for layer in plane])
        nearest_integer = np.rint(summed)
        assert np.max(np.abs(summed - nearest_integer)) < 1e-5
        out.append(nearest_integer[:, centers[:, 0], centers[:, 1]].T.astype(np.int64))
        ideal.append(int(ring.sum()) * STRIDE**2)
    return np.stack(out, axis=1), np.asarray(ideal)


def measure(counts, points):
    bins = np.vstack([xy for xy, _ in counts])
    values = np.vstack([z for _, z in counts])
    low = bins.min(axis=0)
    bounds = bins.max(axis=0) - low + 1
    rows, cols = (bins - low).T
    plane = np.zeros((values.shape[1], *bounds), dtype=np.int64)
    for k, layer in enumerate(plane):
        np.add.at(layer, (rows, cols), values[:, k])
    centers = points // STRIDE - low
    assert (centers >= 0).all() and (centers < bounds).all()
    assert np.all(plane[0, centers[:, 0], centers[:, 1]] > 0)
    total, ideal = ring_statistics(plane, centers)
    coverage = total[:, :, 0] / ideal
    tails = np.log((total[:, :, 1:] + .5) / (total[:, :, :1] + 1.))
    for i in np.linspace(0, len(points)-1, min(71, len(points)), dtype=int):
        r, c = centers[i]
        ry, cx = np.ogrid[:bounds[0], :bounds[1]]
        distance = (ry-r)**2+(cx-c)**2
        for j, (lo, hi) in enumerate(RINGS):
            np.testing.assert_array_equal(plane[:, (distance > lo**2) & (distance <= hi**2)].sum(axis=1), total[i, j])
    return coverage, tails.reshape(len(total), 4), len(np.unique(bins, axis=0))


def stratified_shuffle(x, ok, day, scope, seed, shuffle):
    if not np.any(ok):
        return np.arange(len(ok)), 0
    return shuffle(x, ok, day, scope, seed)


def collect(data, days):
    sys.path.insert(0, str(HERE.parent/"within_scene_context"))
    sys.path.insert(0, str(HERE.parent/"dense_polar_channels"))
    from context import EARLY, bank, get, masks, permutation
    import train_scan as base

    torch = base.adapt.gpu_setup()
    models = []
    rd = data/"dense_polar_channels"
    cache = data/HERE.name
    cache.mkdir(exist_ok=True)
    cutoff = get(base.HERE/"thresholds.json")["locks"]["aligned"]["cal_recall80"]
    levels = cutoff-1., cutoff
    for day in days:
        for seed in base.SEEDS if not models else ():
            _, model = base.model(data, seed, torch)
            model.load_state_dict(torch.load(rd/f"aligned_{seed}.pt", map_location="cpu", weights_only=True))
            models.append(model.cuda().eval())
        scopes = ("train", "cal") if day in EARLY else ("full", "sub")
        domains = {key: masks(data, day, key) for key in scopes}
        calls = {key: bank(data, day, key) for key in scopes}
        active = {}
        for key, entries in calls.items():
            by_tile = defaultdict(list)
            for i, (_, r, c) in enumerate(entries):
                by_tile[(int(r)//512*512, int(c)//512*512)].append(i)
            assert set(by_tile) <= domains[key].keys()
            active[key] = by_tile
        bins = defaultdict(list)
        checked = defaultdict(int)
        cells = defaultdict(int)
        delta = defaultdict(float)
        folder = rd/day
        for name in get(folder/"grid.json")["files"]:
            with np.load(folder/name, allow_pickle=False) as f, torch.inference_mode():
                sr, sc, h, w = map(int, f["core"])
                top, left = (int(t)+s for t, s in zip(f["offset"], (sr, sc)))
                loc = top, left
                keys = [key for key in scopes if loc in domains[key]]
                if not keys:
                    continue
                x = torch.cat([torch.from_numpy(f[k][None,None]).cuda() for k in ("vh", "vv")], dim=1)
                heat = torch.stack([model(x) for model in models]).mean(0)[0,0].cpu().numpy()[sr:sr+h, sc:sc+w]
                for key in keys:
                    valid = domains[key][loc]
                    assert heat.shape == valid.shape
                    ids = active[key].get(loc, [])
                    r, c = (calls[key][ids, 1:].astype(int) - [top, left]).T
                    assert valid[r, c].all()
                    if len(r):
                        error = float(np.max(np.abs(heat[r,c]-calls[key][ids, 0])))
                        assert error < 1e-5, (day, key, error)
                        delta[key] = max(delta[key], error)
                    checked[key] += len(r)
                    vals = tile_counts(heat, valid, top, left, levels)
                    assert vals[1][:,0].sum() == valid.sum()
                    cells[key] += int(valid.sum())
                    bins[key].append(vals)

        report = {}
        for key in scopes:
            orig = calls[key]
            assert checked[key] == len(orig)
            support, tail, nbin = measure(bins[key], orig[:,1:].astype(int))
            admissible = (support >= COVERAGE).all(axis=1)
            design = np.column_stack((orig[:, 0], support, tail))
            nulls = {str(seed): stratified_shuffle(design, admissible, day, key, seed, permutation)
                     for seed in (271, 619)}
            np.savez(cache/f"{day}_{key}_input.npz", x=design, ok=admissible,
                     **{f"perm{k}": v[0] for k, v in nulls.items()})
            report[key] = dict(candidates=len(orig), exact_centers=checked[key],
                center_max_error=delta[key], measured=int(admissible.sum()), cells=cells[key],
                macro_blocks=nbin, direct_ring_recounts=2*min(71,len(orig)),
                median_coverage=np.median(support,axis=0).tolist(), thresholds=list(levels),
                null_singletons={k: v[1] for k, v in nulls.items()})
        from json import dumps
        (HERE/f"admission_{day}.json").write_text(dumps(report, indent=2)+"\n", encoding="utf8")
        print(day, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("days", nargs="+", choices=("20200719", "20200724", "20200824", "20200910"))
    args = parser.parse_args()
    collect(args.data, args.days)
