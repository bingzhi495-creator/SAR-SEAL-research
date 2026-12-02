"""Read empirical VV/VH tails on the original 20 m detector candidate grid."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_local_scale_rank"))
from scale_rank import FAR, NEAR, original, prior, read_window


ARMS = ("marginal", "paired", "permuted")
MIN_VALID = 24
SPREAD_FLOOR = .25
BATCH = 128
SEED = 8003
RINGS = (NEAR, FAR)
DAYS = (*prior.EARLY, *prior.LATER)


def rng(day, point, ring):
    row, col = (int(v) % 2**32 for v in point)
    return np.random.default_rng(np.random.SeedSequence((SEED, int(day), row, col, ring)))


def exceedance(powers, centre, point, day, ring):
    """Use inclusive tails and permute only jointly valid second-channel cells."""
    n = powers.shape[1]
    over = powers >= centre[:, None]
    permuted = rng(day, point, ring).permutation(over[1])
    marginal = over.sum(axis=1)
    both = (over[0] & over[1]).sum()
    shuffled = (over[0] & permuted).sum()
    ranks = -np.log((np.r_[marginal, both, shuffled] + .5) / (n + 1))
    return np.r_[ranks[:2].mean(), ranks[2:]], [both, shuffled, *marginal]


def describe(domain, array, local, points, day, relax=0.):
    visible, center_windows = read_window(domain, array, local, np.zeros((1, 2), dtype=int))
    measured = visible[:, 0].copy()
    center = center_windows[:, :, 0].T
    ring_data = [read_window(domain, array, local, offsets) for offsets in RINGS]
    support = np.column_stack([m.sum(axis=1) for m, _ in ring_data])
    measured &= (support >= MIN_VALID).all(axis=1)
    features = np.zeros((len(local), len(ARMS), 4))
    overlaps = np.zeros((len(local), len(RINGS), 4), dtype=int)
    for i in np.flatnonzero(measured):
        values = [raw[:, i, keep[i]] for keep, raw in ring_data]
        p50, p90 = np.percentile(np.concatenate(values, axis=1), (50, 90), axis=1)
        contrast = (center[i] - p90) / np.maximum(p90 - p50, SPREAD_FLOOR)
        features[i, :, :2] = contrast
        threshold = np.minimum(center[i], center[i] + relax*(p90-center[i]))
        for ring, powers in enumerate(values):
            features[i, :, ring+2], overlaps[i, ring] = exceedance(
                powers, threshold, points[i], day, ring)
    return features, measured, support, overlaps


def independent(domain, array, local, point, day, relax):
    """Scalar coordinate and count reconstruction for selected real candidates."""
    row, col = local
    values = []
    for low, high in ((4, 8), (8, 16)):
        ring = []
        for dr in range(-high, high+1):
            for dc in range(-high, high+1):
                y, x = row+dr, col+dc
                if (low**2 < dr**2 + dc**2 <= high**2 and
                        0 <= y < domain.shape[0] and 0 <= x < domain.shape[1] and domain[y, x]):
                    ring.append(array[:, y, x])
        values.append(ring)
    target = array[:, row, col]
    combined = np.vstack(values)
    central, upper_by_channel = [], []
    for pol in range(2):
        x = np.sort(combined[:, pol])
        lower, upper = np.interp([.5*(len(x)-1), .9*(len(x)-1)], np.arange(len(x)), x)
        central.append((target[pol]-upper)/max(upper-lower, SPREAD_FLOOR))
        upper_by_channel.append(upper)
    thresholds = [min(t, t + relax*(u-t)) for t,u in zip(target, upper_by_channel, strict=True)]
    result = np.tile(central, (3, 2))
    for ring, rows in enumerate(values):
        n = len(rows)
        first = [v[0] >= thresholds[0] for v in rows]
        second = [v[1] >= thresholds[1] for v in rows]
        indices = rng(day, point, ring).permutation(n)
        marg_a, marg_b = [(z+.5)/(n+1) for z in (sum(first), sum(second))]
        joint_n = sum(x and y for x, y in zip(first, second, strict=True))
        perm_n = sum(first[i] and second[j] for i, j in enumerate(indices))
        result[:, ring+2] = (
            -.5*np.log(marg_a*marg_b),
            -np.log((joint_n+.5)/(n+1)),
            -np.log((perm_n+.5)/(n+1)))
    return result


def scope_receipt(measured, support, overlap):
    summary = {"all": len(measured), "supported": int(measured.sum())}
    for i, name in enumerate(("near_80_160_m", "far_160_320_m")):
        ordered = overlap[measured, i]
        conjoined, shuffled, m_vv, m_vh = ordered.T
        summary[name] = {
            "joint_zero_exceedances": int((conjoined == 0).sum()),
            "permuted_zero_exceedances": int((shuffled == 0).sum()),
            "either_marginal_zero_exceedances": int(((m_vv == 0) | (m_vh == 0)).sum()),
            "paired_count_gt_permuted": int((conjoined > shuffled).sum()),
            "paired_count_lt_permuted": int((conjoined < shuffled).sum()),
            "paired_count_equals_permuted": int((conjoined == shuffled).sum()),
            "visible_cells_min_p50_max": (np.quantile(support[measured, i], (0, .5, 1)).tolist()
                                          if measured.any() else None),
        }
    different = (overlap[measured, :, 0] != overlap[measured, :, 1])
    summary["paired_vs_permuted_different_both_rings"] = int(different.all(axis=1).sum())
    summary["paired_vs_permuted_different_any_ring"] = int(different.any(axis=1).sum())
    return summary


def extract(day, data, relax=0., output_study=None, receipt_only=False):
    scopes = ("train", "full") if day in prior.EARLY else ("full", "sub")
    calls = {scope: original(day, data, scope) for scope in scopes}
    all_points = np.vstack([v[:, 1:] for v in calls.values()]).astype(int)
    points, inverse = np.unique(all_points, axis=0, return_inverse=True)
    tiles = defaultdict(list)
    for index, (row, col) in enumerate(points):
        tiles[prior.audit.adapt.tile_name(row, col)].append(index)
    features = np.zeros((len(points), len(ARMS), 4))
    measured = np.zeros(len(points), bool)
    support = np.zeros((len(points), len(RINGS)), dtype=int)
    overlap = np.zeros((len(points), len(RINGS), 4), dtype=int)
    checked = 0
    error = 0.
    cutoff = json.loads((HERE.parent/"dense_polar_channels"/"thresholds.json").read_bytes())[
        "locks"]["aligned"]["cal_recall80"]
    for name, group in tiles.items():
        with np.load(data / "dense_polar_channels" / day / name, allow_pickle=False) as z:
            domain = z["domain"]
            array = np.stack([z["vv"], z["vh"]]).astype("f8")
            offset = z["offset"]
        for start in range(0, len(group), BATCH):
            ids = group[start:start+BATCH]
            local = points[ids] - offset
            assert domain[local[:, 0], local[:, 1]].all()
            v, use, counts, joint = describe(domain, array, local, points[ids], day, relax)
            features[ids], measured[ids], support[ids], overlap[ids] = v, use, counts, joint
            for k in np.flatnonzero(use)[:max(0, 10-checked)]:
                direct = independent(domain, array, local[k], points[ids[k]], day, relax)
                error = max(error, float(np.max(np.abs(v[k]-direct))))
                checked += 1
    assert checked == 10 and error < 1e-10 and np.isfinite(features).all()
    assert not features[~measured].any()
    result, summary, start = {}, {}, 0
    for scope, rows in calls.items():
        ids = inverse[start:start+len(rows)]
        np.testing.assert_array_equal(points[ids], rows[:, 1:])
        result[f"{scope}_calls"] = rows
        result[f"{scope}_features"] = features[ids]
        result[f"{scope}_measured"] = measured[ids]
        summary[scope] = scope_receipt(measured[ids], support[ids], overlap[ids])
        above = rows[:, 0] >= cutoff
        summary[scope]["at_original_lock"] = scope_receipt(
            measured[ids][above], support[ids][above], overlap[ids][above])
        start += len(rows)
    output_study = output_study or (HERE.name if relax == 0. else "west_relaxed_joint_tail")
    if not receipt_only:
        cache = data / output_study
        cache.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(cache / f"{day}_features.npz", **result)
    receipts = HERE.parent / output_study
    receipts.mkdir(exist_ok=True, parents=True)
    receipt = dict(arms=ARMS, channel_order=("VV", "VH"), min_visible_per_ring=MIN_VALID,
        quantile_spread_floor=SPREAD_FLOOR, annulus_full_cell_counts=[len(x) for x in RINGS],
        tail_relaxation=relax, old_inclusive_score_cutoff=cutoff,
        independent_positions_checked=checked, max_absolute_error=error, by_scope=summary)
    (receipts / f"support_{day}.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(day, {s: (v["all"], v["supported"]) for s, v in summary.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("day", choices=DAYS)
    parser.add_argument("--relax", type=float, default=0.)
    parser.add_argument("--output-study", choices=(HERE.name, "west_relaxed_joint_tail"))
    parser.add_argument("--receipt-only", action="store_true")
    args = parser.parse_args()
    if not 0. <= args.relax <= 1.:
        parser.error("--relax must be between zero and one")
    if args.relax and args.output_study == HERE.name:
        parser.error("use a separate study for relaxed tails")
    extract(args.day, args.data, args.relax, args.output_study, args.receipt_only)

