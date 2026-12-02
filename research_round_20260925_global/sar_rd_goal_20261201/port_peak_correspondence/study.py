"""Test a bounded cross-view rank bonus on fixed port search anchors."""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = HERE.parents[1]
DATA = BASE / HERE.name
sys.path[:0] = [str(PUBLIC / "newark_subaperture28")]
from compute import pick, ring_sum, score_grid

RADII = (48, 120)
BUDGETS = (5, 20)
GATES = (20, 50, 120)
PERMUTATIONS = 16
SENSITIVITY_WEIGHTS = {"half": .5, "three_quarters": .75, "full": 1.}
RULES = ("bracket60", "bracket120", "direct_whole_aperture")
GEOD = Geod(ellps="WGS84")
DATES = ("savannah_20250112", "newark_20250128", "long_beach_20250128")


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_case(case):
    if case == DATES[2]:
        import long_beach_case

        return long_beach_case.maps(score_grid, ring_sum)
    if case == DATES[0]:
        src = BASE / "savannah_time_alignment"
        names = ("earlier", "scene_centre", "time_aligned", "later")
        with np.load(src / names[0] / "water_domain.npz", allow_pickle=False) as domain:
            support, wet = domain["scoreable"], domain["water"]
            axes = domain["center_x"], domain["center_y"]
        doc = read(PUBLIC / src.name / "lock.json")
        assert doc["all_four_search_masks_equal"] and int(support.sum()) == doc["common_scoreable"]
        distance_counts = ring_sum(wet.astype("i4"))
        scores = []
        for name in names:
            with np.load(src / name / "plane.npz", allow_pickle=False) as view:
                scores.append(score_grid(view["rd"], wet, support, distance_counts))
        counts = [doc["windows"][name]["alarms"]["rd"]["after_fixed_120m_deduplication"] for name in names]
        return scores, support, axes, names, counts
    src = BASE / "newark_subaperture28"
    names = tuple(f"look{i}" for i in range(1, 5))
    with np.load(src / "water_domain.npz", allow_pickle=False) as domain:
        support, axes = domain["scoreable"], (domain["center_x"], domain["center_y"])
    with np.load(src / "scores.npz", allow_pickle=False) as bundle:
        scores = [bundle[f"{name}_rd"] for name in names]
    doc = read(PUBLIC / src.name / "blind.json")
    assert int(support.sum()) == doc["searchable_cells"] and doc["same_as_original_water_and_domain"]
    counts = [doc["unsuppressed_rank_list_after_120m"][f"{name}_rd"] for name in names]
    return scores, support, axes, names, counts


def assign(distances, radius):
    valid = distances <= radius
    penalty = (min(distances.shape) + 1) * (radius + 1)
    left, right = linear_sum_assignment(np.where(valid, distances, penalty))
    keep = valid[left, right]
    left, right = left[keep], right[keep]
    reference = maximum_bipartite_matching(csr_matrix(valid), perm_type="column")
    assert len(left) == int((reference >= 0).sum())
    return left, right


def arrange(base, witnesses, weight=.25):
    gain = weight * np.maximum(witnesses.max(1) - base, 0.)
    adjusted = base + gain
    assert (adjusted >= base).all()
    order = np.r_[np.arange(3), 3 + np.argsort(-adjusted[3:], kind="stable")]
    assert np.array_equal(np.sort(order), np.arange(len(base)))
    return order


def rank_transfer(peaks, at_anchor, radius, seed):
    anchor, *other = peaks
    base = (len(anchor) - np.arange(len(anchor))) / len(anchor)
    transferred = np.tile(base[:, None], (1, len(other)))
    fixed_cell = transferred.copy()
    observed = []
    matched = np.zeros_like(transferred, dtype=bool)
    for j, view in enumerate(other):
        distances = cdist(anchor[:, 1:], view[:, 1:])
        left, right = assign(distances, radius)
        matched[left, j] = True
        transferred[left, j] = (len(view) - right) / len(view)
        ordered = np.sort(view[:, 0])
        fixed_cell[left, j] = np.searchsorted(ordered, at_anchor[j][left], side="right") / len(view)
        shifts = distances[left, right]
        observed.append(dict(matched=len(left), positive_view_peaks=len(view),
                             median_distance_m=float(np.median(shifts)) if len(shifts) else None))
    paths = {"matched_rank": arrange(base, transferred), "same_cell": arrange(base, fixed_cell)}
    exploratory = {}
    for key, weight in SENSITIVITY_WEIGHTS.items():
        exploratory[f"{key}_matched_rank"] = arrange(base, transferred, weight)
        exploratory[f"{key}_same_cell"] = arrange(base, fixed_cell, weight)
    stratum = np.arange(len(base)) * 4 // len(base)
    for k in range(PERMUTATIONS):
        rng = np.random.default_rng([seed, radius, k])
        control = transferred.copy()
        for j in range(len(other)):
            for block in range(4):
                subset = np.flatnonzero(matched[:, j] & (stratum == block))
                control[subset, j] = transferred[rng.permutation(subset), j]
        np.testing.assert_array_equal(np.sort(control[matched]), np.sort(transferred[matched]))
        paths[f"permuted_{k:02}"] = arrange(base, control)
        for key, weight in SENSITIVITY_WEIGHTS.items():
            exploratory[f"{key}_permuted_{k:02}"] = arrange(base, control, weight)

    changed = {k: int(len(set(order[:20]) - set(range(20)))) for k, order in paths.items()}
    singletons = ~matched.any(1)
    change20 = {k: int(singletons[order[:20]].sum()) for k, order in paths.items() if not k.startswith("permuted")}
    summary = dict(per_other_view=observed, matched_in_any_view=int(matched.any(1).sum()),
                   anchors_without_witness=int(singletons.sum()), baseline_singletons_in_top20=int(singletons[:20].sum()),
                   singles_in_top20=change20, replacements_in_top20=changed,
                   strong_anchor_three_retained_in_all_orders=True)
    # Give one matched anchor the strongest conceivable witness and leave all rivals at their own scores.
    upper = base + .25 * np.where(matched.any(1), 1. - base, 0.)
    rival = base[None, :]
    indices = np.arange(len(base))
    tie_ahead = indices[None, :] < indices[:, None]
    rivals_ahead = (rival > upper[:, None]) | ((rival == upper[:, None]) & tie_ahead)
    earliest = 4 + rivals_ahead[:, 3:].sum(1)
    earliest[:3] = (1, 2, 3)
    possible = {str(k): np.flatnonzero(earliest <= k) for k in BUDGETS}
    assert all(np.isin(order[:k], possible[str(k)]).all() for k in BUDGETS for order in paths.values())
    return {**paths, **exploratory}, summary, possible


def lock(out):
    out.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for index, case in enumerate(DATES):
        maps, mask, axes, labels, counts = load_case(case)
        peaks = [pick(view, mask, *axes) for view in maps]
        assert [len(p) for p in peaks] == counts
        xy = np.column_stack([axis[mask] for axis in axes])
        nearest, cells = cKDTree(xy).query(peaks[0][:, 1:])
        assert np.max(nearest) < 1e-6
        fixed = [m[mask][cells] for m in maps[1:]]
        frozen = {"anchor_points": peaks[0][:, 1:], "anchor_order": np.arange(len(peaks[0]))}
        reports = {}
        for radius in RADII:
            ranked, counts_by_view, possible = rank_transfer(peaks, fixed, radius, index + 27)
            frozen.update({f"{radius}_{key}": value for key, value in ranked.items()})
            frozen.update({f"bound_{radius}_{k}": values for k, values in possible.items()})
            counts_by_view["union_of_potential_prefix_counts"] = {k: len(v) for k, v in possible.items()}
            reports[str(radius)] = counts_by_view
        artifact = out / f"{case}.npz"
        np.savez_compressed(artifact, **frozen)
        receipt[case] = dict(archive_sha256=sha256(artifact.read_bytes()).hexdigest(), overlap_cells=int(mask.sum()),
                             original_view_peak_counts=counts, view_names=list(labels), by_radius=reports)
        print(case, len(peaks[0]), int(mask.sum()), flush=True)
    return dict(cases=receipt, before_reference=True, formal_confirmation_scored=False)


def known_refs(case):
    if case == DATES[2]:
        import long_beach_case

        return long_beach_case.references()
    if case == DATES[0]:
        root = BASE / "savannah_reference_complete"
        confirmed = read(PUBLIC / root.name / "counts.json")
        areas = read(PUBLIC / "savannah_repeat_search" / "results.json")
        with np.load(root / "anonymous_complete_searchable.npz", allow_pickle=False) as file:
            result = {rule: file[f"earlier__{rule}"] for rule in RULES}
        for rule, rows in result.items():
            label = confirmed["windows"]["earlier"]["reference_by_rule"][rule]["searchable"]
            assert len(rows) == label["complete"]
        return 32617, result, areas["where"]["included_searched_area_inside_chart_and_common_geodesic_km2"]
    root = BASE / "newark_subaperture28"
    summary = read(PUBLIC / root.name / "results.json")
    with np.load(root / "reference.npz", allow_pickle=False) as file:
        result = {rule: file[rule] for rule in RULES}
    for rule, rows in result.items():
        assert len(rows) == summary["reference"][rule]["scored"]
    return 32618, result, summary["area_km2"]


def number(distances, radius):
    if not distances.size:
        return 0
    graph = csr_matrix(distances <= radius)
    return int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())


def minimum_alerts(distances, target):
    if target == 0:
        return None
    stop = bisect_left(range(distances.shape[1] + 1), target, key=lambda k: number(distances[:, :k], 120))
    return stop if stop <= distances.shape[1] else None


def compare(case, indexed, orders, bounds):
    epsg, groups, area = known_refs(case)
    converter = Transformer.from_crs(epsg, 4326, always_xy=True)
    lon, lat = converter.transform(*indexed.T)
    frozen = {}
    for label, points in groups.items():
        distances = np.empty((len(points), len(indexed)))
        for i, point in enumerate(points):
            distances[i] = GEOD.inv(np.full(len(lon), point[0]), np.full(len(lon), point[1]), lon, lat)[-1]
        anchor = number(distances[:, :20], 120)
        selected = {}
        for name, order in orders.items():
            moved = distances[:, order]
            selected[name] = dict(
                matched={str(k): {str(g): number(moved[:, :k], g) for g in GATES} for k in BUDGETS},
                minimum_alerts_for_anchor_top20_hits=minimum_alerts(moved, anchor))
        sensitivity = {}
        for radius in RADII:
            for name in SENSITIVITY_WEIGHTS:
                stem = f"{radius}_{name}_"
                real = selected.pop(stem + "matched_rank")
                cell = selected.pop(stem + "same_cell")
                scores = [selected.pop(stem + f"permuted_{k:02}") for k in range(PERMUTATIONS)]
                controls = [r["matched"]["20"]["120"] for r in scores]
                budgets = [r["minimum_alerts_for_anchor_top20_hits"] for r in scores
                           if r["minimum_alerts_for_anchor_top20_hits"] is not None]
                sensitivity[stem.rstrip("_")] = dict(matched_rank=real, same_cell=cell,
                    permuted_top20_min_median_max=[min(controls), float(np.median(controls)), max(controls)],
                    permuted_minimum_alerts_min_median_max=[min(budgets), float(np.median(budgets)), max(budgets)]
                    if budgets else None)
        if case == DATES[0]:
            before = read(PUBLIC / "savannah_time_alignment" / "results.json")["windows"]["earlier"]
            expected = before[label]["hits_at_20_50_120m"]
            for k in BUDGETS:
                assert [selected["anchor_order"]["matched"][str(k)][str(g)] for g in GATES] == expected[f"rd__cap{k}"]
        elif case == DATES[1]:
            before = read(PUBLIC / "newark_subaperture28" / "results.json")["matches"][label]
            for k in BUDGETS:
                expected = before[f"look1_rd__cap{k}"]
                assert all(selected["anchor_order"]["matched"][str(k)][str(g)] == expected[str(g)] for g in GATES)
        elif label.startswith("bracket"):
            by_clock = read(PUBLIC / "long_beach_clock_check" / "results.json")["window_specific_all_selected_civil"]
            expected = by_clock["provider"][label]["arms"]
            for k in BUDGETS:
                for g in GATES:
                    assert selected["anchor_order"]["matched"][str(k)][str(g)] == expected[f"rd__cap{k}"]["matched"][str(g)]
        assert all(np.array_equal(np.sort(x), np.arange(len(indexed))) for x in orders.values())
        frozen[label] = dict(references=len(points), matchable_using_every_anchor=number(distances, 120),
                             optimistic_prefix_upper={n: number(distances[:, ids], 120) for n, ids in bounds.items()},
                             arms=selected, exploratory_weight_sensitivity=sensitivity)
    return dict(common_area_km2=area, comparisons=frozen)


def score(out, receipt):
    assert receipt["before_reference"]
    answer = {}
    for case, claims in receipt["cases"].items():
        path = out / f"{case}.npz"
        assert sha256(path.read_bytes()).hexdigest() == claims["archive_sha256"]
        with np.load(path, allow_pickle=False) as z:
            points = z["anchor_points"]
            ranked = {name: z[name] for name in z.files if name != "anchor_points" and not name.startswith("bound_")}
            bounds = {name: z[name] for name in z.files if name.startswith("bound_")}
        answer[case] = compare(case, points, ranked, bounds)
    return dict(scenes=answer, sources_independent_acquisitions=len(answer),
                true_precision=None, true_false_alarm_density=None, formal_confirmation_scored=False)


def main(stage):
    if stage == "lock":
        save(HERE / "lock.json", lock(DATA))
    elif stage == "score":
        save(HERE / "results.json", score(DATA, read(HERE / "lock.json")))
    else:
        reference = read(HERE / "lock.json")
        observed = read(HERE / "results.json")
        with TemporaryDirectory(prefix="peak_repeat_", dir=DATA) as f:
            folder = Path(f)
            assert lock(folder) == reference
            assert score(folder, reference) == observed
        save(HERE / "verification.json", dict(lock_and_score_recomputed=True,
             one_to_one_assignments_checked_with_sparse_maximum_matching=True,
             formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score", "verify"))
    main(parser.parse_args().stage)
