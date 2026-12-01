"""Independent frozen-feature retrieval, spatial disjointness and within-group permutation checks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from shapely.geometry import MultiPoint, box
from shapely.strtree import STRtree


HERE = Path(__file__).resolve().parent
ARMS = ("position", "shift", "brightness")
SIZES = (16, 8, 4, 2)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_features(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].astype(np.float64) for key in archive.files}


def normalized_features(train, other, arm):
    train_pair, test_pair = [], []
    for view in ("rd", "focused"):
        k = f"{view}_{arm}"
        a = train[k]
        assert len(a) == 240 and np.isfinite(other[k]).all()
        mu = a.mean(axis=0)
        sd = a.std(axis=0).clip(min=1e-4)
        train_pair.append((a-mu)/sd)
        test_pair.append((other[k]-mu)/sd)
    a, b = train_pair
    perm = (np.arange(len(a)).reshape(-1, 16)[:, (np.arange(16)-1) % 16]).ravel()
    gram = a.T @ a + np.eye(a.shape[1]) * (len(a)/10)
    maps = [solve(gram, a.T @ ref, assume_a="pos") for ref in (b, b[perm])]
    x, y = test_pair
    return x, x @ maps[0], x @ maps[1], y


def ranks(scores, assignment):
    correct = scores[np.arange(len(scores)), assignment]
    diff = scores-correct[:, None]
    return 1 + (diff > 1e-12).sum(axis=1) + ((np.abs(diff) <= 1e-12).sum(axis=1)-1)/2


def score_groups(views, ids, record):
    n, k = ids.shape
    same = np.arange(k)
    shifted = (same-1) % k
    flags, top_columns = {}, []
    for arm, (x, paired, wrong, y) in views.items():
        rows = {mode: [] for mode in record["methods"][arm]}
        for group in ids:
            s, p, w = [1-cdist(a[group], y[group], metric="cosine") for a in (x, paired, wrong)]
            assert np.isfinite([s, p, w]).all()
            for mode, score, target in (
                ("direct", s, same), ("paired_ridge", p, same), ("wrong_early_ridge", w, same),
                ("wrong_late_pair", p, shifted), ("direct_wrong_late_pair", s, shifted)
            ):
                rows[mode].append(ranks(score, target))
            if arm == "position":
                top = s.argmax(axis=1)
                assert np.all((np.abs(s-s.max(1)[:,None]) <= 1e-12).sum(1) == 1)
                top_columns.append(top)
        flags[arm] = {}
        for mode, items in rows.items():
            rr = np.stack(items)
            metrics = dict(top1=(rr == 1).mean(), top3=(rr <= 3).mean(),
                           mrr=np.reciprocal(rr).mean(), mean_rank=rr.mean())
            out = record["methods"][arm][mode]
            assert out["queries"] == n*k and out["groups"] == n
            assert all(abs(out[m]-v) < 1e-10 for m, v in metrics.items())
            flags[arm][mode] = rr == 1
    return flags, np.stack(top_columns)


def permutation_check(best, observed, seed):
    # Uniform independent bijections within each observed group. All scores are held fixed.
    rng = np.random.default_rng(seed)
    reps = 19999
    out = []
    for start in range(0, reps, 512):
        n = min(512, reps-start)
        assignment = rng.random((n,*best.shape)).argsort(axis=2)
        out.extend((assignment == best).sum((1,2)).tolist())
    hits = np.asarray(out)
    exceed = int(np.count_nonzero(hits >= observed))
    return dict(seed=seed, permutations=reps, at_least_observed=exceed, observed_hits=observed,
                upper_tail_p=(exceed+1)/(reps+1), null_top1_quantiles_025_5_975=(
                    np.quantile(hits, [.025,.5,.975])/best.size).tolist(),
                conditional_null="Within each fixed group, all bijections from RD rows to focused rows are exchangeable.")


def paired_blocks(flags, blocks):
    p = flags["position"]["direct"]
    b = flags["brightness"]["direct"]
    rows = []
    for block in sorted(set(blocks)):
        sel = np.array([v == block for v in blocks])
        n, hit, bright = p[sel].size, int(p[sel].sum()), int(b[sel].sum())
        rows.append(dict(queries=n, position_hits=hit, brightness_hits=bright,
                         position_rate=hit/n, position_minus_brightness=(hit-bright)/n,
                         position_minus_chance=hit/n-1/p.shape[1]))
    # Anonymous ordering. These blocks are fixed parts of one pass per day, not independent voyages.
    rows.sort(key=lambda r: (r["queries"],r["position_hits"],r["brightness_hits"]))
    omit = []
    for row in rows:
        n = p.size-row["queries"]
        if n:
            delta = ((p.sum()-row["position_hits"])-(b.sum()-row["brightness_hits"]))/n
            omit.append(float(delta))
    return dict(anonymous_blocks=rows, position_minus_brightness=float(p.mean()-b.mean()),
                leave_one_block_out_delta_range=[min(omit),max(omit)] if omit else None)


def verify(data):
    folder = data/"paired_feature_external/private"
    groups = load(folder/"groups.json")
    official = load(HERE/"results.json")["dates"]
    admission = load(HERE/"admission.json")
    early = read_features(data/"paired_feature_space/20200719.npz")
    audit, all_polygons, day_of = {}, [], []
    scoring_tables = 0
    for day in sorted(groups):
        test = read_features(folder/f"{day}.npz")
        n = len(test["rd_position"])
        assert n == admission[day]["kept"] and all(len(a) == n for a in test.values())
        with np.load(folder/f"bounds_{day}.npz", allow_pickle=False) as f:
            pts = f["vertices"]
        assert pts.shape == (n,128,2)
        polygons = [MultiPoint(a).convex_hull for a in pts]
        assert all(p.is_valid and p.area > 0 for p in polygons)
        all_polygons.extend(polygons)
        day_of.extend([day]*n)
        views = {arm: normalized_features(early, test, arm) for arm in ARMS}
        audit[day] = {}
        for scope, grouped in groups[day].items():
            table, assigned = {}, set()
            for k in SIZES:
                rows = grouped[str(k)]
                record = official[day][scope][str(k)]
                if not rows:
                    assert record is None
                    table[str(k)] = None
                    continue
                ids = np.array([r["indices"] for r in rows], dtype=int)
                assert ids.shape == (len(rows), k) and ids.min() >= 0 and ids.max() < n
                assert np.unique(ids).size == ids.size and not assigned.intersection(ids.ravel())
                assigned.update(ids.ravel())
                blocks = [tuple(r["block"]) for r in rows]
                assert record["distinct_blocks"] == len(set(blocks))
                for group, (i,j) in zip(ids,blocks):
                    region = box(i*61440,j*61440,(i+1)*61440,(j+1)*61440)
                    assert all(region.intersects(polygons[idx]) for idx in group)
                chance = np.arange(1,k+1, dtype=float)
                for m, expect in (("top1",1/k),("top3",min(k,3)/k),("mrr",np.reciprocal(chance).mean())):
                    assert abs(record["chance"][m]-expect) < 1e-12
                flags, best = score_groups(views, ids, record)
                scoring_tables += 15
                item = dict(queries=ids.size, distinct_blocks=len(set(blocks)),
                            direct_top1={arm:int(flags[arm]["direct"].sum()) for arm in ARMS},
                            direct_wrong_top1={arm:int(flags[arm]["direct_wrong_late_pair"].sum()) for arm in ARMS},
                            block_comparison=paired_blocks(flags,blocks))
                if scope == "geographic" and k == 16:
                    item["permutation"] = permutation_check(best,item["direct_top1"]["position"],int(day))
                table[str(k)] = item
            assert n-len(assigned) == admission[day]["grouping"][scope]["unpaired_singletons"]
            audit[day][scope] = table
    tree = STRtree(all_polygons)
    within, across, maximum = 0, 0, 0.0
    for i, polygon in enumerate(all_polygons):
        for j in tree.query(polygon):
            if j <= i:
                continue
            inter = polygon.intersection(all_polygons[j]).area
            maximum = max(maximum, inter)
            if inter > 1e-6:
                if day_of[i] == day_of[j]:
                    within += 1
                else:
                    across += 1
    assert within == across == 0
    return dict(all_valid_windows=len(all_polygons), overlapping_window_pairs_same_day=within,
                overlapping_window_pairs_cross_day=across, max_intersection_m2=float(maximum),
                verified_metric_tables=scoring_tables, dates=audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    result = verify(parser.parse_args().data)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n", encoding="utf8")
