"""Lock background evidence from preceding independent coastal acquisitions."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "range_band_randomized_control"))
import audit

SOURCES = {
    "newark_20250123": ("newark_january_search/plane_cache.npz", "newark_january_search/water_domain.npz",
                       "newark_january_search/water_blind.npz", "newark_phase_history/plane_cache.npz",
                       "newark_phase_history/utm18/water_domain.npz", 32618, 309),
    "newark_20250128": ("newark_jan28_search/plane_cache.npz", "newark_jan28_search/water_domain.npz",
                       "newark_jan28_search/water_blind.npz", "newark_phase_history/plane_cache.npz",
                       "newark_phase_history/utm18/water_domain.npz", 32618, 300),
    "savannah_20250112": ("savannah_time_alignment/scene_centre/plane.npz",
                         "savannah_time_alignment/scene_centre/water_domain.npz",
                         "savannah_time_alignment/scene_centre/water_blind.npz",
                         "phase_history_rd/plane_cache.npz", "phase_history_rd/water_domain.npz", 32617, 165),
}
SEEDS = tuple(range(31, 47))
BASE_SEED = 19
CELL = 24.
MIN_DISPLACEMENT = 240.
SEARCH_RADIUS = 48.
MAX_NEAREST = 18.
BLOCK = 1200.


@dataclass
class Grid:
    xy: np.ndarray
    wet: np.ndarray
    core: np.ndarray
    xband: dict


def grids(data, plane, domain, epsg, ring_sum):
    from pyproj import Transformer

    with np.load(audit.ordinary(data/plane), allow_pickle=False) as src:
        xyz, spacing = src["xyz"], float(src["spacing"])
        fields = {k: src[k] for k in ("rd", "focused")}
    with np.load(audit.ordinary(data/domain), allow_pickle=False) as src:
        wet, core = src["water"], src["scoreable"]
        xy = np.stack([src["center_x"], src["center_y"]], axis=-1)
    projection = Transformer.from_crs(4978, epsg, always_xy=True)
    regenerated = np.stack(projection.transform(*np.moveaxis(xyz, -1, 0))[:2], axis=-1)
    np.testing.assert_allclose(regenerated, xy, rtol=0, atol=1e-6)
    assert spacing == CELL and np.array_equal(core, wet & (ring_sum(wet.astype("i4")) >= 36))
    assert all(np.all(np.isfinite(f[wet]) & (f[wet] > 0)) for f in fields.values())
    return Grid(xy, wet, core, fields)


def suppress(coords, order):
    vicinity = cKDTree(coords).query_ball_point(coords, 120.)
    omit = set()
    keep = []
    for idx in order:
        if idx not in omit:
            keep.append(idx)
            omit.update(vicinity[idx])
    return np.array(keep, dtype=int)


def baseline(grid, score_grid, ring_sum, archived, expected_peaks):
    z = score_grid(grid.xband["rd"], grid.wet, grid.core, ring_sum(grid.wet.astype("i4")))
    peaks = grid.core & (z > 0.) & (z == maximum_filter(z, 3, mode="constant", cval=-np.inf))
    row, col = np.nonzero(peaks)
    coords, signal = grid.xy[peaks], z[peaks]
    keep = suppress(coords, np.lexsort((col, row, -signal)))
    assert len(keep) == expected_peaks
    names = dict(cap5=keep[:5], cap20=keep[:20], z4=keep[signal[keep] >= 4.])
    with np.load(audit.ordinary(archived), allow_pickle=False) as z:
        for label, ix in names.items():
            np.testing.assert_array_equal(z[f"rd__{label}"], np.column_stack((signal[ix], coords[ix])))
    return coords[keep], signal[keep], row[keep], col[keep]


def historical_percentiles(old, coords, score_grid, ring_sum):
    xy = old.xy[old.core]
    cells = ring_sum(old.wet.astype("i4"))
    rid, gid = (score_grid(old.xband[k], old.wet, old.core, cells)[old.core] for k in ("rd", "focused"))
    percentiles = np.column_stack([(rankdata(v, method="average")-1.)/(len(v)-1) for v in (rid, gid)])
    percentiles = np.column_stack((percentiles, percentiles.min(axis=1)))
    tree = cKDTree(xy)
    distance, _ = tree.query(coords)
    neighborhoods = tree.query_ball_point(coords, SEARCH_RADIUS)
    q = np.full((len(coords), 3), np.nan)
    for i in np.flatnonzero(distance <= MAX_NEAREST):
        q[i] = percentiles[neighborhoods[i]].max(axis=0)
    return q


def donor_sets(coords, signal, mask_edge, available):
    # Find the largest common movable set without changing its own donor marginal.
    cuts = np.quantile(signal, [.25, .5, .75])
    blocks = np.floor(coords/BLOCK).astype(int)
    strata = np.column_stack((np.searchsorted(cuts, signal), np.searchsorted([72.,216.], mask_edge), blocks))
    sets = []
    for key in np.unique(strata[available], axis=0):
        ix = np.flatnonzero(available & np.all(strata == key, axis=1))
        if len(ix) < 2:
            continue
        legal = cdist(coords[ix], coords[ix]) >= MIN_DISPLACEMENT
        rng = np.random.default_rng(BASE_SEED)
        bad = (len(ix)+1.)**2
        cost = np.where(legal, rng.random(legal.shape), bad)
        np.fill_diagonal(cost, len(ix)+1.)
        _, col = linear_sum_assignment(cost)
        active = col != np.arange(len(ix))
        assert np.all(legal[np.flatnonzero(active), col[active]])
        if active.any():
            assert np.array_equal(np.sort(col[active]), np.flatnonzero(active))
            sets.append(ix[active])
    return sets


def permutations(coords, subsets, seed):
    mapping = np.arange(len(coords))
    rng = np.random.default_rng(seed)
    for ix in subsets:
        allowed = cdist(coords[ix], coords[ix]) >= MIN_DISPLACEMENT
        row, col = linear_sum_assignment(np.where(allowed, rng.random(allowed.shape), len(ix)+1.))
        assert allowed[row, col].all()
        mapping[ix[row]] = ix[col]
    return mapping


def apply(signal, prior, active, column, width):
    score = signal.copy()
    score[active] -= width * np.clip((prior[active, column]-.9)/.1, 0., 1.)
    return score


def receipt(path):
    return sha256(audit.ordinary(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf8")


def lock(data, project, cache, output=None):
    sys.path.insert(0, str(project / "denmark_rd_blind_search"))
    from search import ring_sum, score_grid

    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (plane, domain, alarms, old_plane, old_domain, epsg, n) in SOURCES.items():
        current = grids(data, plane, domain, epsg, ring_sum)
        old = grids(data, old_plane, old_domain, epsg, ring_sum)
        coords, baseline_scores, rows, cols = baseline(current, score_grid, ring_sum, data/alarms, n)
        distance_to_mask_edge = distance_transform_edt(np.pad(current.wet, 1))[rows+1, cols+1]*CELL
        history = historical_percentiles(old, coords, score_grid, ring_sum)
        available = np.isfinite(history).all(axis=1)
        subsets = donor_sets(coords, baseline_scores, distance_to_mask_edge, available)
        active = np.zeros(len(coords), bool)
        for subset in subsets:
            active[subset] = True
        assert active.any() and np.all(available[active])
        actual = {"original": baseline_scores, "old_rd": apply(baseline_scores, history, active, 0, .5),
                  "old_gec": apply(baseline_scores, history, active, 1, .5),
                  "joint": apply(baseline_scores, history, active, 2, .5),
                  "joint_025": apply(baseline_scores, history, active, 2, .25),
                  "joint_1": apply(baseline_scores, history, active, 2, 1.)}
        jumps = []
        for seed in SEEDS:
            perm = permutations(coords, subsets, seed)
            np.testing.assert_array_equal(np.sort(perm[active]), np.flatnonzero(active))
            assert np.array_equal(active, perm != np.arange(len(coords)))
            jumps.extend(np.linalg.norm(coords[perm[active]]-coords[active], axis=1))
            for way, column in (("old_rd", 0), ("old_gec", 1), ("joint", 2)):
                actual[f"sham_{way}_{seed}"] = apply(baseline_scores, history[perm], active, column, .5)
        assert min(jumps) >= MIN_DISPLACEMENT
        scores = {key: np.lexsort((cols, rows, -v)) for key, v in actual.items()}
        assert np.array_equal(scores["original"], np.arange(n))
        for k,v in actual.items():
            assert np.array_equal(v[~active], baseline_scores[~active]) and np.all(v <= baseline_scores)
        target = cache/f"{name}.npz"
        np.savez_compressed(target, coords=coords, **{f"r_{k}": v for k,v in scores.items()},
                            **{f"s_{k}": v for k,v in actual.items()})
        results[name] = dict(anchors=n, historical_core_cells=int(old.core.sum()), current_core_cells=int(current.core.sum()),
                             historical_support=int(available.sum()), paired_sham_support=int(active.sum()),
                             nearest_old_observed_m=MAX_NEAREST, valid_sham_groups=len(subsets),
                             min_max_sham_displacement_m=[min(jumps),max(jumps)],
                             penalties_nonzero={k:int((v<baseline_scores).sum()) for k,v in actual.items()
                                                if not k.startswith("sham_")},
                             fixed_z4_alarms={k:int((v>=4.).sum()) for k,v in actual.items()},
                             candidate_sha256=receipt(target), original_coordinates_and_z_verified=True)
        print(name, results[name]["anchors"], results[name]["historical_support"],
              results[name]["paired_sham_support"], flush=True)
    write(output or HERE/"lock.json", dict(days=results, reference_inputs_opened=False, formal_confirmation_scored=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("cache", type=Path)
    a=p.parse_args()
    lock(a.data, a.project, a.cache)

