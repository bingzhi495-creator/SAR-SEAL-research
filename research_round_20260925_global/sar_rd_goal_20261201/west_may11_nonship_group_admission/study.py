"""Find disjoint explicit nonship groups with actual originally scored May11 peaks."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CAP = 6


def load_method(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def components(neighborhoods):
    """Rows are connected if their possible reference sets share an identity."""
    linked = {}
    for i, refs in enumerate(neighborhoods):
        for ref in refs:
            linked.setdefault(ref, []).append(i)
    visited, seen_refs = set(), set()
    for i in range(len(neighborhoods)):
        if i in visited:
            continue
        stack, rows, refs = [i], [], set()
        visited.add(i)
        while stack:
            row = stack.pop()
            rows.append(row)
            refs.update(neighborhoods[row])
            for ref in neighborhoods[row]:
                if ref in seen_refs:
                    continue
                seen_refs.add(ref)
                for neighbor in linked[ref]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
        yield rows, refs


def projected_xyz(grid, geo, base):
    lon, lat = geo[2].transform(*base.projected(grid, geo[1]).T)
    return base.coordinates(lon, lat)


def choose(calls, labels, refs, geo, surface, api, base):
    points = np.asarray([p for _, p in refs])
    roles = np.asarray([r for r, _ in refs])
    tree = cKDTree(points)
    archived = cKDTree(projected_xyz(calls[:, 1:], geo, base))
    old = tree.query_ball_point(archived.data, 200.)
    if any(len(ids) != 1 for ids in old):
        raise ValueError("A previously admitted archive reference is no longer uniquely anchored")
    old_ids = {ids[0] for ids in old}
    if len(old_ids) != len(calls) or not np.array_equal(roles[[ids[0] for ids in old]] == "ship", labels):
        raise ValueError("A previously admitted reference role changed")
    unused = set(np.flatnonzero(roles == "nonship")) - old_ids
    lon, lat = base.lonlat(points[sorted(unused)])
    wet, origin, _, forward = geo
    ref_grid = np.floor((np.column_stack(forward(lon, lat)) - origin) / [20., -20.]).astype(int)[:, ::-1]
    grid = np.unique((ref_grid[:, None, None] + base.offsets(base.OFFSET)).reshape(-1, 2), axis=0)
    sample_xyz = projected_xyz(grid, geo, base)
    local = tree.query_ball_point(sample_xyz, 200.)
    buffer = tree.query_ball_point(sample_xyz, 260.)
    dense = np.array([len(unused.intersection(neighbors)) >= 2 for neighbors in local], dtype=bool)
    no_other_role = np.array([all(roles[n] == "nonship" for n in neighbors) for neighbors in buffer])
    no_old_ref = np.array([old_ids.isdisjoint(neighbors) for neighbors in buffer])
    disjoint_old_calls = archived.query(sample_xyz)[0] > 300.
    allowed = dense & no_other_role & no_old_ref & disjoint_old_calls
    indices = np.flatnonzero(allowed)
    neighborhood = grid[indices, None, None] + base.offsets(base.RADIUS)
    same_core = (neighborhood // 512 == grid[indices, None, None] // 512).all(axis=-1)
    plane = base.projected(neighborhood, origin)
    wet_support = same_core & api["shapely"].intersects_xy(wet, plane[..., 0], plane[..., 1])
    counts = wet_support.reshape(len(indices), (2*base.RADIUS+1)**2)
    nominal = (wet_support[:, base.RADIUS, base.RADIUS] & (counts[:, surface.NEAR].sum(1) >= 30)
               & (counts[:, surface.FAR].sum(1) >= 60))
    eligible = indices[nominal]
    pixels = counts[nominal].sum(1)
    picks = []
    for group, ids in components([buffer[i] for i in eligible]):
        best = min(group, key=lambda j: (-int(pixels[j]), *grid[eligible[j]]))
        picks.append((int(pixels[best]), grid[eligible[best]], ids))
    picks.sort(key=lambda p: (-p[0], *p[1]))
    used_blocks, first, remaining = set(), [], []
    for item in picks:
        block = tuple(item[1] // 512)
        if block not in used_blocks:
            used_blocks.add(block)
            first.append(item)
        else:
            remaining.append(item)
    selected = (first + remaining)[:CAP]
    counts = {
        "archived_unique_nonship_reference_count": int((~labels).sum()),
        "same_day_explicit_nonship_reference_count": int(np.count_nonzero(roles == "nonship")),
        "unused_explicit_nonship_reference_count": len(unused),
        "grid_centres": len(grid),
        "has_at_least_two_unused_nonship_refs_200m": int(dense.sum()),
        "also_no_other_role_at_260m": int((dense & no_other_role).sum()),
        "also_no_old_reference_at_260m": int((dense & no_other_role & no_old_ref).sum()),
        "also_no_old_candidate_at_300m": int(allowed.sum()),
        "also_nominally_supported": len(eligible),
        "independent_viable_groups": len(picks),
        "distinct_explicit_nonship_refs_in_viable_260m_sets": sum(len(p[2]) for p in picks),
        "selected_groups": len(selected),
        "selected_groups_nominal_512_blocks": len({tuple(item[1]//512) for item in selected}),
        "selected_groups_possible_explicit_refs": sum(len(p[2]) for p in selected),
    }
    return selected, counts, tree, archived


def measure(base, surface, geo, picks, tree, archived, fields, valid, scores, anchors, high):
    mid, offset = base.FIELD, base.OFFSET
    view = np.s_[mid-offset:mid+offset+1, mid-offset:mid+offset+1]
    anchor_error = float(np.max(np.abs(scores[-len(anchors):, mid, mid] - anchors[:, 0])))
    score_gate = anchor_error <= base.MAX_ANCHOR_ERROR
    centers, peaks = [], []
    diagnostics = {"center_observed": 0, "candidate_9x9_peak_observed": 0,
                   "highest_peak_same_group_only": 0, "highest_peak_old_candidates_over_240m": 0}
    for i, (_, nominal, group) in enumerate(picks):
        diagnostics["center_observed"] += int(valid[i, mid, mid])
        if valid[i, mid, mid] and base.well_supported(surface, fields[i], valid[i], mid, mid, nominal, 0, 0):
            centers.append(float(scores[i, mid, mid]))
        cells = nominal + base.offsets(mid)
        core = (cells // 512 == nominal // 512).all(axis=-1)
        admissible = valid[i] & core
        masked = np.where(admissible, scores[i], -np.inf)
        supported = minimum_filter(admissible.astype("u1"), size=9, mode="constant", cval=0) > 0
        maximum = masked == maximum_filter(masked, size=9, mode="constant", cval=-np.inf)
        choices = np.argwhere((supported & maximum)[view]) - offset
        if not len(choices):
            continue
        diagnostics["candidate_9x9_peak_observed"] += 1
        r, c = min(choices, key=lambda rc: (-masked[rc[0]+mid, rc[1]+mid], rc @ rc, *rc))
        xyz = projected_xyz((nominal + [r, c])[None], geo, base)
        nearby = set(tree.query_ball_point(xyz, 200.)[0])
        if len(nearby) < 2 or not nearby.issubset(group):
            continue
        diagnostics["highest_peak_same_group_only"] += 1
        if float(archived.query(xyz)[0][0]) <= 240.:
            continue
        diagnostics["highest_peak_old_candidates_over_240m"] += 1
        if base.well_supported(surface, fields[i], valid[i], r+mid, c+mid, nominal, r, c):
            peaks.append(float(scores[i, r+mid, c+mid]))
    return {
        "archived_control_max_raw_score_error": anchor_error,
        "archived_same_raw_score_gate_passed": score_gate,
        "diagnostics": diagnostics,
        "supported_centre_count": len(centers),
        "supported_independent_group_peak_count": len(peaks),
        "comparable_reference_center": base.groups(centers, high) if score_gate else None,
        "comparable_independent_group_peak": base.groups(peaks, high) if score_gate else None,
    }


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / p) for p in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    base = load_method("west_may11_below_high_admission/study.py")
    may = load_method("west_early_extreme_rank/may_maps.py")
    roles = load_method("west_early_extreme_rank/may_admission.py")
    reconstruction = load_method("west_may11_surface_admission/study.py")
    surface = load_method("west_ground_background_surface/study.py")
    roles.libraries(data, project)
    api = may.libraries(data, project)
    api["torch"].set_num_threads(2)
    with np.load(may.ordinary(data / "early_native_candidate_pool" / f"{base.DAY}_train.npz"),
                 allow_pickle=False) as arrays:
        calls, labels, nominal = arrays["calls"], arrays["is_ship"], arrays["nominal"]
    prior = base.load(base.PRIOR / "lock.json")
    signature = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
    if signature != prior["ordinary_candidate_sha256"][base.DAY]:
        raise ValueError("The archived scores/candidate set changed")
    high = prior["score_thresholds"]["high"]
    anchors = calls[(~labels) & nominal & (calls[:, 0] >= high) & (calls[:, 0] <= high+.25)]
    if len(anchors) != 2:
        raise ValueError("Expected two exact archived-score controls")
    roster = roles.read(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    source, water, _, zone, origin, inverse = roles.recover_domain(project, base.DAY, roster)
    forward = api["transformer"].from_crs(4326, zone, always_xy=True).transform
    geo = api["transform"](forward, water), origin, inverse, forward
    refs, _ = roles.references(project, source, water)
    picks, selection, tree, archived = choose(calls, labels, refs, geo, surface, api, base)
    print(selection, flush=True)
    grid = np.array([item[1] for item in picks], dtype="<i8").reshape(-1, 2)
    lock = {
        "protocol_sha256": base.digest(HERE / "PROTOCOL_ZH.md"),
        "archived_candidate_bank_sha256": signature,
        "frozen_study_grid_sha256": sha256(grid.tobytes()).hexdigest(),
        "geometry_selection": selection, "score_cut": high,
        "preselected_archived_controls": len(anchors),
        "old_score_anchor_error_tolerance": base.MAX_ANCHOR_ERROR,
        "local_chart_count": 0, "new_centre_score_read_before_lock": False,
    }
    if picks:
        targets = np.vstack((np.column_stack((np.zeros(len(grid)), grid)), anchors))
        scene = base.scene_for(may, targets, geo, api, zone)
        required = reconstruction.requested_members(may, project, scene, source["product"], roster, api)
        lock["local_chart_count"] = len(required)
    base.write(output / "lock.json", lock)
    if picks:
        print(len(required), "local charts", flush=True)
        physical = reconstruction.stream_requested(may, project, scene, required, api)
        field, valid = base.windows(scene, api["normalize"])
        score = base.cnn(project, data, may, api, field)
        measured = measure(base, surface, geo, picks, tree, archived, field, valid, score, anchors, high)
    else:
        physical, measured = None, None
    result = {"geometry_selection": selection, "physical_archive": physical, "admission": measured,
              "full_scene_candidate_generation_or_nms": False, "new_training_or_formal_scoring": False}
    base.write(output / "results.json", result)
    print(measured, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="may_group_verify_", dir=HERE) as temp:
            fresh = Path(temp)
            run(args.project, args.data, fresh)
            names = ("lock.json", "results.json")
            if any((fresh / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent replay disagrees")
        base = load_method("west_may11_below_high_admission/study.py")
        base.write(HERE / "verification.json", {"byte_identical_independent_replay": True,
                   "sha256": {n: base.digest(HERE / n) for n in (*names, "study.py")}})
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
