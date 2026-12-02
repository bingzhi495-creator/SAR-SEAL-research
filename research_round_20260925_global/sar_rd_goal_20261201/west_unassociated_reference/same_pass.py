"""Check late frozen alarms against same-pass reference and focused observations."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "echo_native_confirmation"))
import confirm_native as native

RADII = (100, 200, 400)
SHIFT = {"north": (-60, 0), "south": (60, 0), "west": (0, -60), "east": (0, 60)}


def gate_source():
    file = PUBLIC / "native_confirm_error_strata" / "audit.py"
    spec = importlib.util.spec_from_file_location("reference_audit_phase_gate", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.restore_gate


def coordinates(calls, aff, inv):
    from score_ground import xyz

    lon, lat = inv.transform(*(aff * (calls[:, 2] + .5, calls[:, 1] + .5)))
    return xyz(lat, lon).T


def bound(d, radius):
    if not len(d) or not d.shape[1]:
        return 0
    eligible = d <= radius
    matches = maximum_bipartite_matching(csr_matrix(eligible), perm_type="column")
    optimum = int((matches >= 0).sum())
    assert optimum <= min(int(eligible.any(0).sum()), int(eligible.any(1).sum()))
    assert np.unique(matches[matches >= 0]).size == optimum
    return optimum


def mark_identities(points, refs, original_roles):
    """Replay known pair consumption and preserve the exact baseline score order."""
    labels = np.asarray([label for label, _ in refs])
    target = np.asarray([p for _, p in refs])
    distances = cdist(points, target)
    tree = cKDTree(target)
    order = tree.query_ball_point(points, 200.)
    claimed = set()
    verified_roles = []
    for i, adjacent in enumerate(order):
        # Use the scoring implementation's distance order, including exact ties.
        ranked = sorted(adjacent, key=lambda j: np.linalg.norm(points[i] - target[j]))
        ship = next((j for j in ranked if labels[j] == "ship" and j not in claimed), None)
        seen = set(labels[adjacent])
        if ship is not None:
            claimed.add(ship)
            verified_roles.append("tp")
        elif "ship" in seen:
            verified_roles.append("duplicate")
        elif "uncertain" in seen:
            verified_roles.append("ignored")
        elif "nonship" in seen:
            verified_roles.append("explicit_nonship")
        else:
            verified_roles.append("unmatched")
    np.testing.assert_array_equal(verified_roles, original_roles)
    eligible_ships = set(np.flatnonzero(labels == "ship"))
    rem = np.asarray(sorted(eligible_ships - claimed), dtype=int)
    missing = distances[original_roles == "unmatched"]
    nearest = missing.min(axis=1)
    assert (nearest > 200).all()
    return dict(
        nearest_evaluated_reference_partitions={
            "200_to_400m": int((nearest <= 400).sum()),
            "400_to_800m": int(((nearest > 400) & (nearest <= 800)).sum()),
            "above_800m": int((nearest > 800).sum()),
        },
        evaluated_ships_not_yet_matched=len(rem),
        extra_distinct_ship_bound_preserving_original_matches={
            str(radius): bound(missing[:, rem], radius) for radius in (200, 400, 800)
        },
        unmatched_with_any_candidate_ship_at_800m=int((missing[:, labels == "ship"] <= 800).any(1).sum()),
    )


def product_reference(day, points, refs):
    from grid import common
    from score_ground import reference_by_product
    from shapely.geometry import box
    from shapely.prepared import prep

    folder, feature, *_ = common(day)
    product = feature["properties"]["product"]
    whole = reference_by_product(folder / "source.csv", {product: prep(box(-181, -91, 181, 91))})[product]
    reference = {(role, tuple(xyz)) for role, xyz in refs}
    outside = [(role, xyz) for role, xyz in whole if (role, tuple(xyz)) not in reference]
    assert len(outside) + len(refs) == len(whole)
    distances = cdist(points, np.asarray([p for _, p in outside], dtype=float).reshape(-1, 3))
    labels = np.asarray([role for role, _ in outside])
    return dict(outside_evaluated_reference_counts=Counter(labels),
                unmatched_touching_outside_reference_at_200m=int((distances <= 200).any(1).sum()),
                by_radius={
        str(radius): {role: int((distances[:, labels == role] <= radius).any(1).sum())
                      for role in ("ship", "nonship", "uncertain")}
        for radius in (200, 400, 800)
    })


def mask_at(mask, coords):
    row, col = coords.T
    valid = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
    valid[valid] = mask[row[valid], col[valid]]
    return valid


def count_roles(roles, availability, d, radii):
    return {role: dict(available=int((availability & (roles == role)).sum()),
                       nearby={str(radius): int((availability & (roles == role) & (d <= radius)).sum())
                               for radius in radii})
            for role in ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")}


def focused_support(day, data, scorer, admitted, refs, aff, inv, roles, focus_cut):
    from context import masks

    file = data / "west_echo_only_route" / f"{day}_echo.npz"
    with np.load(file, allow_pickle=False) as source:
        measured = native.echo.scope_mask(masks(data, day, "full"), source["full_mask"].shape)
        assert not (measured & ~source["full_mask"]).any()
    archive = data / "paired_dense_teacher" / f"{day}_calls.npz"
    with np.load(archive, allow_pickle=False) as entry:
        all_peaks = entry["focused_teacher"]
    assert mask_at(measured, all_peaks[:, 1:].astype(int)).all()
    peaks = all_peaks[all_peaks[:, 0] >= focus_cut]
    labels = np.asarray([role for _, role in scorer.mark(peaks, refs, aff, inv)])
    xyz = coordinates(peaks, aff, inv)
    nearest = cKDTree(xyz)
    cells = admitted[:, 1:].astype(int)
    centers = mask_at(measured, cells)
    true_distance, closest = nearest.query(coordinates(admitted, aff, inv))
    hits = true_distance <= 200
    status = count_roles(roles, centers, true_distance, RADII)
    supported_unknown = centers & (roles == "unmatched") & hits
    categories = dict(Counter(labels[closest[supported_unknown]]))
    shifts = {}
    for name, offset in SHIFT.items():
        moved = admitted.copy()
        moved[:, 1:] += offset
        common = centers & mask_at(measured, moved[:, 1:].astype(int))
        displaced = nearest.query(coordinates(moved, aff, inv))[0]
        shifts[name] = {role: dict(common_centers=int((common & (roles == role)).sum()),
                                   true_200=int((common & (roles == role) & hits).sum()),
                                   shifted_200=int((common & (roles == role) & (displaced <= 200)).sum()))
                        for role in ("tp", "explicit_nonship", "unmatched")}
    keep = ~centers | hits
    return dict(available_pair_roles=dict(Counter(roles[centers])), pair_checked_roles=status,
                phase_unknown_nearest_peak_reference_roles_at_200=categories,
                shift_controls=shifts, focus_peaks_at_frozen_working_point=len(peaks),
                focus_confirmation_deleted_roles=dict(Counter(roles[~keep]))), scorer.mark(admitted[keep], refs, aff, inv)


def run(data, project):
    scorer, old, route, _ = native.prepare(data, project)
    earlier_cal = native.get(PUBLIC / "echo_native_confirmation" / "calibration.json")
    stored = native.get(PUBLIC / "echo_native_confirmation" / "results.json")
    gate = gate_source()(data, project, scorer, old, route, earlier_cal)
    focus_cut = native.get(PUBLIC / "paired_dense_teacher" / "thresholds.json")["locks"]["focused_teacher"]["cal_recall80"]
    phase_column = native.phase.ARMS.index("phase256")
    by_day = {}
    totals = defaultdict(list)
    area = 0.
    ships = 0
    for day in native.DAYS:
        _, values = next(native.mask_banks(day, data))
        rd, refs, exposed, aff, inv, features, support, _, _, _ = native.raw_entry(day, values, route, True)
        keep = (rd[:, 0] >= route["compact"]) & (~support | (features[:, phase_column] >= gate))
        calls = rd[keep]
        fixed = scorer.mark(calls, refs, aff, inv)
        roles = np.asarray([role for _, role in fixed])
        prior = stored["daily"][day]["full"]["compact"]["fixed_old_first_stage"]["gate_phase256"]
        assert Counter(roles) == prior
        points = coordinates(calls, aff, inv)
        new, filtered = focused_support(day, data, scorer, calls, refs, aff, inv, roles, focus_cut)
        n = sum(role == "ship" for role, _ in refs)
        area += exposed
        ships += n
        totals["phase_gate"].extend(fixed)
        totals["focus_at_200_gate_missing_kept"].extend(filtered)
        by_day[day] = dict(area_km2=exposed, reference_ships=n,
            original_roles=dict(Counter(roles)), existing_reference=mark_identities(points, refs, roles),
            whole_product=product_reference(day, points[roles == "unmatched"], refs),
            focused_processed_observations=new, focus_gate_roles=dict(Counter(role for _, role in filtered)))
        print(day, by_day[day]["original_roles"], by_day[day]["focus_gate_roles"], flush=True)
    from score_ground import metrics
    pooled = Counter(role for _, role in totals["phase_gate"])
    assert (pooled["tp"], pooled["unmatched"], pooled["explicit_nonship"], pooled["duplicate"], ships) == (137,211,203,1,169)
    final = {key: dict(fixed=metrics(Counter(role for _, role in scored), ships, area, None),
                       at_136=native.point(sorted(scored, key=lambda row:-row[0]), ships, area, 136),
                       max_at_area_budget=scorer.summaries(sorted(scored, key=lambda row:-row[0]),
                                                         ships, area, {})["ranking"]["max_tp_at_area_budget"])
             for key, scored in totals.items()}
    document = dict(formal_confirmation_scored=False, matched_reference_is_not_independent_truth=True,
                    focus_is_same_pass_same_sensor=True, focused_july_frozen_threshold=focus_cut,
                    exposure_km2=area, baseline_ships=ships, pooled_fixed_and_tail=final, days=by_day)
    (HERE / "same_pass.json").write_text(
        json.dumps(document, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    run(args.data, args.project)
