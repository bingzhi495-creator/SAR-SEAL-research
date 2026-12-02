"""Measure whether off-centre focused structure explains local native-RD background."""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATA = HERE.parents[1] / HERE.name
sys.path.insert(0, str(PUBLIC / "newark_local_range_rerank"))
from experiment import grid_for_day, attach_reference_geometry, directions, pvp, source_refs
from experiment import FROM, TO, GEOD, score_grid, ring_sum, greedy, association

DAYS = ("23", "28", "savannah")
ARMS = ("original", "rd_same_support", "paired", "rotated", "permuted", "paired_gate", "mean_only", "scale_only")
CONTEXTS = ("rd_same_support", "paired", "rotated", "permuted")
RULES = ("bracket60", "bracket120", "direct_whole_aperture")
GATES = (20, 50, 120)
K = (5, 20)
OFFSETS = np.stack(np.meshgrid(np.arange(-6, 7), np.arange(-6, 7), indexing="ij"), axis=-1).reshape(-1, 2)
RING = OFFSETS[np.max(np.abs(OFFSETS), axis=1) >= 3]
QUERIES = np.r_[[[0, 0]], RING]


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def anchor_data(day):
    if day == "savannah":
        import savannah_case

        arrays, focus, phase, to_geo, to_grid = savannah_case.inputs()
    else:
        ctx, arrays = grid_for_day(day)
        with np.load(HERE.parents[1] / ctx["search"] / "plane_cache.npz", allow_pickle=False) as src:
            focus = src["focused"]
        phase, _ = pvp(ctx)
        to_geo, to_grid = FROM, TO
    x, y, wet, core, power, receipt = arrays
    assert np.all(np.isfinite(focus[wet])) and np.all(focus[wet] > 0)
    coords = np.stack((x, y), axis=-1)
    scores = score_grid(power, wet, core, ring_sum(wet.astype("i4")))
    peaks = core & (scores > 0) & (scores == maximum_filter(scores, 3, mode="constant", cval=-np.inf))
    rows, cols = np.nonzero(peaks)
    values, positions = scores[peaks], coords[peaks]
    rank = np.lexsort((cols, rows, -values))
    kept = greedy(rank, positions)
    assert len(kept) == receipt["alarms"]["rd"]["after_fixed_120m_deduplication"]
    assert int((values[kept] >= 4.).sum()) == receipt["alarms"]["rd"]["z4"]
    original = positions[kept]
    ll = np.column_stack(to_geo.transform(*original.T))
    east, north = directions(ll, phase).T
    bearing = np.degrees(np.arctan2(east, north))
    lo, la, _ = GEOD.fwd(*ll.T, bearing, np.full(len(ll), 24.))
    gradient = np.column_stack(to_grid.transform(lo, la)) - original
    gradient /= np.linalg.norm(gradient, axis=1)[:, None]
    tangent = np.column_stack((-gradient[:, 1], gradient[:, 0]))
    rd, gec = (10. * np.log10(np.where(wet, image, 1.)) for image in (power, focus))
    return np.column_stack((rows[kept], cols[kept])), original, values[kept], rd, gec, coords, wet, tangent


def lookup(indices, wet):
    h, w = wet.shape
    r, c = np.moveaxis(indices, -1, 0)
    i, j = np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)
    return i, j, (r == i) & (c == j) & wet[i, j]


def donors(anchor, coords, wet, gec, axis):
    requested = anchor + QUERIES
    potential = requested[:, None, :] + RING
    qr, qc, okay = lookup(requested, wet)
    gr, gc, allowed = lookup(potential, wet)
    allowed &= np.max(np.abs(potential - anchor), axis=-1) >= 3
    shift = coords[gr, gc] - coords[qr, qc][:, None, :]
    absolute = np.linalg.norm(shift, axis=-1)
    normalized = shift / np.maximum(absolute[:, :, None], 1e-6)
    result = []
    for direction in (axis, np.array([axis[1], -axis[0]])):
        along = normalized @ direction
        parts, support = [], okay.copy()
        for side in (-1, 1):
            take = allowed & (along * side > 0.)
            # Stable ties use the registered array of ring offsets.
            ranked = np.argsort(np.where(take, -along * side, np.inf), axis=1, kind="stable")[:, :4]
            support &= np.take_along_axis(take, ranked, axis=1).all(axis=1)
            parts.append(np.take_along_axis(gec[gr, gc], ranked, axis=1))
        result.append((np.median(np.column_stack(parts), axis=1), support))
    return requested, result


def fit(x, y):
    vx, vy = x - x.mean(), y - y.mean()
    slope = max(0., float(vx @ vy) / max(float(vx @ vx) * 1.1, 1e-10))
    return y.mean() - slope * x.mean(), slope


def errors(x, y, fold):
    values = []
    for keep in (fold, ~fold):
        a, b = fit(x[keep], y[keep])
        rest = y[~keep] - (a + b * x[~keep])
        values.append(float(np.sqrt(np.mean(rest ** 2))))
    return np.asarray(values)


def one(anchor, coords, wet, rd, gec, axis, seed):
    queries, fields = donors(anchor, coords, wet, gec, axis)
    values, valid = fields[0]
    alternate, supported = fields[1]
    common = valid & supported
    if not common[0]:
        return None
    good = common.copy()
    good[0] = False
    if good.sum() < 36:
        return None
    r, c = queries[good].T
    y = rd[r, c]
    parity = (r + c) % 2 == 0
    if min(parity.sum(), (~parity).sum()) < 12:
        return None
    slant = values[good]
    rotate = alternate[good]
    wrong = slant.copy()
    shell = np.max(np.abs(queries[good] - anchor), axis=1)
    rng = np.random.default_rng(seed)
    displaced = 0
    for s in (3, 4, 5, 6):
        for p in (False, True):
            group = np.flatnonzero((shell == s) & (parity == p))
            permuted = rng.permutation(group)
            wrong[permuted] = slant[np.roll(permuted, 1)]
            if len(group) > 1:
                displaced += len(group)
    np.testing.assert_array_equal(np.sort(wrong), np.sort(slant))
    constant = np.zeros_like(slant)
    predictors = (constant, slant, rotate, wrong)
    centre = (0., values[0], alternate[0], values[0])
    scores, held_out = [], []
    pieces = None
    for x, x0 in zip(predictors, centre, strict=True):
        a, b = fit(x, y)
        sigma = max(np.std(y - a - b*x), .5*np.std(y), 1e-6)
        scores.append((rd[tuple(anchor)] - a - b*x0)/sigma)
        held_out.append(errors(x, y, parity))
        if pieces is None and x is slant:
            sigma0 = max(np.std(y), 1e-6)
            pieces = ((rd[tuple(anchor)] - a - b*x0)/sigma0,
                      (rd[tuple(anchor)] - y.mean())/sigma)
    return scores, np.asarray(held_out), float(np.subtract(*np.quantile(gec[r, c], (.75, .25)))), int(good.sum()), displaced, pieces


def run_day(day):
    ix, positions, scores, rd, gec, coords, wet, axes = anchor_data(day)
    variants = dict.fromkeys(ARMS)
    for arm in ARMS:
        variants[arm] = scores.copy()
    audit = []
    scene_seed = 20250112 if day == 'savannah' else int(day)
    for i, (anchor, axis) in enumerate(zip(ix, axes, strict=True)):
        observed = one(anchor, coords, wet, rd, gec, axis, [20261203, scene_seed, i])
        if observed is None:
            continue
        values, residuals, iqr, size, displaced, pieces = observed
        for arm, value in zip(CONTEXTS, values, strict=True):
            variants[arm][i] = value
        improved = bool((residuals[1] < residuals[0]).all())
        if improved:
            variants["paired_gate"][i] = values[1]
        variants["mean_only"][i], variants["scale_only"][i] = pieces
        audit.append((i, residuals, iqr, size, displaced, improved))
    assert len(audit) > 20
    errors_by_anchor = np.stack([a[1] for a in audit]).mean(axis=2)
    heterogeneity = np.asarray([a[2] for a in audit])
    high = heterogeneity >= np.median(heterogeneity)
    metrics = {}
    for label, mask in (("all", np.ones(len(high), bool)), ("high_gec_iqr", high), ("lower_gec_iqr", ~high)):
        e = errors_by_anchor[mask]
        metrics[label] = dict(candidates=len(e), median_rmse_db=dict(zip(CONTEXTS,np.median(e, axis=0).tolist(),strict=True)),
            median_improvement_over_rd_only_db=dict(zip(CONTEXTS,np.median(e[:, [0]] - e, axis=0).tolist(),strict=True)),
            paired_lower_rmse_than_permuted=int((e[:, 1] < e[:, 3]).sum()),
            paired_lower_rmse_than_rotated=int((e[:, 1] < e[:, 2]).sum()))
    arms = {arm: np.argsort(-values, kind="stable") for arm, values in variants.items()}
    assert np.array_equal(arms["original"], np.arange(len(scores)))
    unavailable = np.ones(len(ix), dtype=bool)
    unavailable[[a[0] for a in audit]] = False
    for name, values in variants.items():
        np.testing.assert_array_equal(values[unavailable], scores[unavailable])
        np.testing.assert_array_equal(np.sort(arms[name]), np.arange(len(scores)))
    summary = dict(all_fixed_anchors=len(ix), shared_measurable=len(audit), heldout_gate_used=sum(a[-1] for a in audit),
                   donor_cells_per_prediction=8, min_median_max_heldout_support_cells=np.quantile([a[3] for a in audit], [0,.5,1]).tolist(),
                   displaced_ring_cells=sum(a[4] for a in audit),
                   total_modeled_ring_cells=sum(a[3] for a in audit),
                   cutoff_gec_iqr_db=float(np.median(heterogeneity)),
                   holdout=metrics, changed_top20_positions={a: len(set(o[:20]) - set(range(20))) for a,o in arms.items()})
    return positions, variants, arms, summary


def lock(cache):
    cache.mkdir(exist_ok=True, parents=True)
    days = {}
    for day in DAYS:
        pos, scores, orders, summary = run_day(day)
        t = cache / f"day_{day}.npz"
        np.savez_compressed(t, positions=pos, **{f"rank_{k}": v for k,v in orders.items()}, **{f"score_{k}":v for k,v in scores.items()})
        summary["candidate_table_sha256"] = sha256(t.read_bytes()).hexdigest()
        days[day] = summary
        print(day, summary["shared_measurable"], summary["holdout"]["high_gec_iqr"], flush=True)
    return dict(days=days, before_reference=True, formal_confirmation_scored=False)


def count(distances, radius):
    if not distances.size:
        return 0
    return int((maximum_bipartite_matching(csr_matrix(distances <= radius), perm_type="column") >= 0).sum())


def score(cache, registered):
    assert registered["before_reference"]
    out = {}
    for day in DAYS:
        path = cache / f"day_{day}.npz"
        assert sha256(path.read_bytes()).hexdigest() == registered["days"][day]["candidate_table_sha256"]
        with np.load(path, allow_pickle=False) as z:
            xy = z["positions"]
            ranks = {name: z[f"rank_{name}"] for name in ARMS}
            z4 = {name: z[f"score_{name}"][ranks[name]] >= 4. for name in ARMS}
        if day == "savannah":
            import savannah_case

            truth, area = savannah_case.refs()
            to_geo = savannah_case.FROM
        else:
            ctx, _ = grid_for_day(day)
            ctx, area = attach_reference_geometry(ctx)
            truth = source_refs(ctx)
            to_geo = FROM
        positions = np.column_stack(to_geo.transform(*xy.T))
        results = {}
        for label in RULES:
            ll = truth[label]
            dist = np.empty((len(ll), len(positions)))
            for i,p in enumerate(ll):
                dist[i] = GEOD.inv(np.full(len(positions),p[0]),np.full(len(positions),p[1]),*positions.T)[-1]
            base = count(dist[:, :20], 120)
            results[label] = dict(references=len(ll), reachable_at_120=count(dist,120), arms={})
            for arm, order in ranks.items():
                reordered = dist[:, order]
                table = {str(k): {str(g): count(reordered[:, :k], g) for g in GATES} for k in K}
                least = bisect_left(range(len(order)+1), base, key=lambda m: count(reordered[:, :m],120)) if base else None
                results[label]["arms"][arm] = dict(at_cap=table, minimum_alerts_for_old_top20_hits=least,
                       standardized_score_z4_alerts=int(z4[arm].sum()), z4_matches_at_120=count(reordered[:, z4[arm]],120))
        if day == "savannah":
            old = read(PUBLIC / "savannah_time_alignment" / "results.json")["windows"]["scene_centre"]
            for rule, v in results.items():
                original = old[rule]["hits_at_20_50_120m"]
                for k in K:
                    assert list(v["arms"]["original"]["at_cap"][str(k)].values()) == original[f"rd__cap{k}"]
        else:
            old = read(PUBLIC / "newark_local_range_rerank" / "results.json")["days"][day]
            for rule, v in results.items():
                old_lookup = old["matched_one_to_one"][rule]["original"]
                for k in K:
                    assert old_lookup[f"cap{k}"] == v["arms"]["original"]["at_cap"][str(k)]
        out[day] = dict(area_km2=area, groups=results)
        print(day, "fixed prior control matched", flush=True)
    return dict(days=out, true_precision=None, true_false_alarm_density=None, formal_confirmation_scored=False)


def main(mode):
    if mode == "lock":
        save(HERE / "lock.json", lock(DATA))
    elif mode == "score":
        save(HERE / "results.json", score(DATA, read(HERE / "lock.json")))
    else:
        with TemporaryDirectory(prefix="background_replay_", dir=DATA) as folder:
            replay = Path(folder)
            receipt = read(HERE / "lock.json")
            assert lock(replay) == receipt
            assert score(replay, receipt) == read(HERE / "results.json")
        save(HERE / "verification.json", dict(repeated_maps_and_reference_scores_exact=True,
                                         formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "score", "verify"))
    main(parser.parse_args().mode)
