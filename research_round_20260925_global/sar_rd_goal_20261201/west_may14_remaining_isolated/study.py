"""Complete metadata-eligible isolated May14 references after the original cap."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyproj import Geod
from scipy.ndimage import maximum_filter, minimum_filter

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARCHIVED_STUDY = PUBLIC / "west_may14_hard_background_admission"
DAY = "20200514"


def module(path):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / path)))


def best_peak(base, nominal, valid, score):
    mid, offset = base.FIELD, base.OFFSET
    cells = nominal + base.offsets(mid)
    support = valid & (cells//512 == nominal//512).all(axis=-1)
    masked = np.where(support, score, -np.inf)
    complete = minimum_filter(support.astype("u1"), size=9, mode="constant", cval=0) > 0
    maximum = masked == maximum_filter(masked, size=9, mode="constant", cval=-np.inf)
    choices = np.argwhere((complete & maximum)[mid-offset:mid+offset+1, mid-offset:mid+offset+1]) - offset
    if len(choices):
        return min(choices, key=lambda rc: (-masked[rc[0]+mid, rc[1]+mid], rc @ rc, *rc))
    return None


def new_selection(base, may14, groups, calls, labels, refs, geo, surface, api, previous_lock):
    old, counts = may14.select(groups, base, calls, labels, refs, geo, surface, api)
    old_grid = np.asarray([p[1] for p in old], dtype="<i8").reshape(-1, 2)
    if (counts != previous_lock["frozen_selection_geometry"]
            or sha256(old_grid.tobytes()).hexdigest() != previous_lock["frozen_ground_grid_sha256"]):
        raise ValueError("Prior geometric cohort does not reproduce")
    covered = set().union(*(p[2] for p in old))
    all_grid, ids, isolated = base.choose(calls, labels, refs, geo, surface, api)
    added = [(grid, int(i)) for grid, i in zip(all_grid, ids, strict=True) if i not in covered]
    if len(added) > 3:
        raise ValueError("Registered additional isolated-screen cap exceeded")
    if isolated != counts["single"]:
        raise ValueError("Isolated candidate metadata differs from original")
    original_blocks = {tuple(x // 512) for x in old_grid}
    possible = {
        "previous_locked_candidates": len(old),
        "previous_possible_label_identities": len(covered),
        "original_isolated_candidates_with_nominal_support": isolated["eligible_land_geometry_and_core"],
        "new_independent_label_identities": len(added),
        "new_centres_in_previous_512_cell_blocks": sum(tuple(g // 512) in original_blocks for g, _ in added),
        "new_independent_512_cell_blocks": len({tuple(g // 512) for g, _ in added}),
    }
    return old, old_grid, added, possible


def assess(base, may14, groups, surface, geo, refs, tree, archived, old, added, fields, valid, score, high):
    geod = Geod(ellps="WGS84")
    points = np.asarray([p for _, p in refs])
    ref_lon, ref_lat = base.lonlat(points)
    mid = base.FIELD
    previous = []
    for i, (_, nominal, _) in enumerate(old):
        displacement = best_peak(base, nominal, valid[i], score[i])
        if displacement is not None:
            previous.append(groups.projected_xyz((nominal + displacement)[None], geo, base)[0])
    counts = {"previous_complete_peaks_in_replay": len(previous), "new_observed_center": 0,
              "new_complete_peak": 0, "new_unique_same_spherical_and_wgs84_reference": 0,
              "new_distance_buffers_pass": 0}
    centers, peaks = [], []
    for i, (nominal, ref) in enumerate(added, start=len(old)):
        counts["new_observed_center"] += int(valid[i, mid, mid])
        if valid[i, mid, mid] and base.well_supported(surface, fields[i], valid[i], mid, mid, nominal, 0, 0):
            centers.append(float(score[i, mid, mid]))
        displacement = best_peak(base, nominal, valid[i], score[i])
        if displacement is None:
            continue
        counts["new_complete_peak"] += 1
        grid = (nominal + displacement)[None]
        xyz = groups.projected_xyz(grid, geo, base)
        if tree.query_ball_point(xyz, 200.)[0] != [ref]:
            continue
        lon, lat = geo[2].transform(*base.projected(grid, geo[1]).T)
        _, _, distance = geod.inv(np.broadcast_to(lon, ref_lon.shape), np.broadcast_to(lat, ref_lat.shape),
                                  ref_lon, ref_lat)
        if np.flatnonzero(distance <= 200.).tolist() != [ref]:
            continue
        counts["new_unique_same_spherical_and_wgs84_reference"] += 1
        if float(archived.query(xyz)[0][0]) <= 240. or (previous and np.any(
                np.linalg.norm(np.asarray(previous) - xyz, axis=1) <= 240.)):
            continue
        counts["new_distance_buffers_pass"] += 1
        r, c = displacement
        if base.well_supported(surface, fields[i], valid[i], r+mid, c+mid, nominal, r, c):
            peaks.append(float(score[i, r+mid, c+mid]))
    return {"diagnostics": counts, "center_scores": may14.bands(centers, high),
            "independent_candidate_scores": may14.bands(peaks, high)}


def run(project, root, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / p) for p in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    base = module("west_may11_below_high_admission/study.py")
    groups = module("west_may11_nonship_group_admission/study.py")
    wide = module("west_may11_nonship_group_wide/study.py").context(base)
    may14 = module("west_may14_hard_background_admission/study.py")
    physical = module("west_may11_surface_admission/study.py")
    may = module("west_early_extreme_rank/may_maps.py")
    roles = module("west_early_extreme_rank/may_admission.py")
    surface = module("west_ground_background_surface/study.py")
    roles.libraries(root, project)
    api = may.libraries(root, project)
    api["torch"].set_num_threads(2)
    roster = roles.read(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    prior = base.load(base.PRIOR / "lock.json")
    previous = base.load(ARCHIVED_STUDY / "lock.json")
    source, zone, geo, refs, tree, archived, calls, y, _, summary = may14.candidate_metadata(
        DAY, root, project, base, groups, may, roles, prior, roster, api)
    if summary != previous["dates"][DAY]:
        raise ValueError("Earlier references or acquisition same-day metadata changed")
    old, old_grid, added, counts = new_selection(base, may14, groups, calls, y, refs, geo, surface, api, previous)
    print("Geometry locked:", counts, flush=True)
    high = previous["original_high_threshold"]
    nearest = np.argsort(abs(calls[:, 0] - high), kind="stable")
    anchors = calls[np.r_[nearest[~y[nearest]][:2], nearest[y[nearest]][:1]]]
    actual_grid = np.asarray([item[0] for item in added], dtype="<i8").reshape(-1, 2)
    grid = np.vstack((old_grid, actual_grid))
    targets = np.vstack((np.column_stack((np.zeros(len(grid)), grid)), anchors))
    scene = wide.scene_for(may, targets, geo, api, zone)
    required = physical.requested_members(may, project, scene, source["product"], roster, api)
    base.write(output / "lock.json", {
        "protocol_sha256": base.digest(HERE / "PROTOCOL_ZH.md"),
        "previous_study_lock_sha256": base.digest(ARCHIVED_STUDY / "lock.json"),
        "previous_study_results_sha256": base.digest(ARCHIVED_STUDY / "results.json"),
        "new_grid_sha256": sha256(actual_grid.tobytes()).hexdigest(), "new_score_read_before_lock": False,
        "preflight": counts, "original_score_high": high, "stored_score_anchors": len(anchors),
        "required_local_charts": len(required), "old_proposal_distance_m": 240, "peak_search_radius_20m_cells": 6,
    })
    with patch.dict(physical.stream_requested.__globals__, {"DAY": DAY}):
        stats = physical.stream_requested(may, project, scene, required, api)
    field, valid = wide.windows(scene, api["normalize"])
    score = wide.cnn(project, root, may, api, field)
    # The previous study used six targets followed by three controls. Drop the disjoint additions for its exact replay.
    original = np.r_[np.arange(len(old)), np.arange(len(grid), len(grid) + len(anchors))]
    previous_fit = may14.measure(wide, groups, surface, geo, old, tree, archived, field[original], valid[original],
                                 score[original], anchors, high)
    previous_receipt = base.load(ARCHIVED_STUDY / "results.json")["actual_may14"]
    one = json.loads(json.dumps(previous_fit, allow_nan=False))
    changed_keys = [key for key, value in previous_receipt.items()
                    if key != "max_absolute_raw_anchor_error" and one[key] != value]
    if changed_keys or not previous_fit["archived_score_comparison_pass"]:
        raise ValueError(f"Prior group replay or score anchors failed: fields={changed_keys}; "
                         f"anchor error={previous_fit['max_absolute_raw_anchor_error']}")
    result = assess(wide, may14, groups, surface, geo, refs, tree, archived, old, added, field, valid, score, high)
    base.write(output / "results.json", {
        "preflight": counts, "prior_cohort_counts_exact": True,
        "max_absolute_archived_score_error": previous_fit["max_absolute_raw_anchor_error"],
        "new_candidate_diagnostics": result, "physical_archive": stats,
        "new_training_or_formal_scoring": False, "full_area_false_alarm_rate": False,
    })
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="may14_remaining_verify_", dir=HERE) as temp:
            fresh = Path(temp)
            run(args.project, args.data, fresh)
            names = ("lock.json", "results.json")
            if any((fresh / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent replay disagrees")
        base = module("west_may11_below_high_admission/study.py")
        base.write(HERE / "verification.json", {"byte_identical_independent_replay": True,
                   "sha256": {n: base.digest(HERE / n) for n in (*names, "study.py")}})
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
