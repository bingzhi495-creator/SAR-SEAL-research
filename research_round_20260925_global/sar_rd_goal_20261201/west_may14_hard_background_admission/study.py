"""Check genuinely new May14 background and a July06 metadata comparison."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATES = ("20200514", "20200706")


def module(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def candidate_metadata(day, root, project, base, groups, may, roles, prior, roster, api):
    path = may.ordinary(root / "early_native_candidate_pool" / f"{day}_train.npz")
    with np.load(path, allow_pickle=False) as arrays:
        calls, y, nominal = arrays["calls"], arrays["is_ship"], arrays["nominal"]
    signature = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
    if signature != prior["ordinary_candidate_sha256"][day]:
        raise ValueError("Original archived candidate bank differs")
    with patch.dict(roles.recover_domain.__globals__, {"DAYS": ("20200511", day)}):
        source, water, area, zone, origin, inverse = roles.recover_domain(project, day, roster)
    forward = api["transformer"].from_crs(4326, zone, always_xy=True).transform
    geo = api["transform"](forward, water), origin, inverse, forward
    refs, roles_count = roles.references(project, source, water)
    role_values = np.asarray([role for role, _ in refs])
    tree = cKDTree(np.asarray([point for _, point in refs]))
    archived = cKDTree(groups.projected_xyz(calls[:, 1:], geo, base))
    matches = tree.query_ball_point(archived.data, 200.)
    if any(len(ids) != 1 for ids in matches):
        raise ValueError("Expected one original exact archive reference")
    old_refs = [ids[0] for ids in matches]
    if len(set(old_refs)) != len(calls) or not np.array_equal(role_values[old_refs], np.where(y, "ship", "nonship")):
        raise ValueError("Archive reference roles differ")
    unseen = int(roles_count["nonship"] - (~y).sum())
    summary = {
        "original_candidate_sha256": signature,
        "registered_platform": source["product"].split("_")[0],
        "registered_water_area_km2": round(area, 8),
        "water_public_roles": dict(roles_count),
        "archive_unique_ship": int(y.sum()),
        "archive_unique_explicit_nonship": int((~y).sum()),
        "explicit_nonship_outside_old_archive": unseen,
    }
    return source, zone, geo, refs, tree, archived, calls, y, nominal, summary


def select(groups, base, calls, y, refs, geo, surface, api):
    groups_picks, groups_counts, _, _ = groups.choose(calls, y, refs, geo, surface, api, base)
    singles_grid, ids, singles_counts = base.choose(calls, y, refs, geo, surface, api)
    multi = [("same_role_group", grid, references) for _, grid, references in groups_picks[:3]]
    covered = set().union(*(row[2] for row in multi))
    single = [("isolated_reference", grid, {int(i)}) for grid, i in zip(singles_grid, ids, strict=True)
              if i not in covered][:3]
    picks = multi + single
    diagnostics = {"multi": groups_counts, "single": singles_counts,
                   "final_picked": dict(Counter(kind for kind, *rest in picks))}
    return picks, diagnostics


def bands(values, high):
    shifted = np.asarray(values) - high
    return {
        "supported": len(shifted),
        "at_or_above_high": int(np.count_nonzero(shifted >= 0)),
        "strictly_below_high": int(np.count_nonzero(shifted < 0)),
        "symmetric_band_counts": {
            w: {
                "at_or_above_high": int(np.count_nonzero((shifted >= 0) & (shifted <= w))),
                "below_high": int(np.count_nonzero((shifted < 0) & (shifted >= -w))),
            } for w in (.25, .5, 1.)
        },
    }


def measure(base, groups, surface, geo, picks, tree, archived, fields, valid, scores, anchors, high):
    centres, peaks, diag = {}, {}, {}
    mid, offset = base.FIELD, base.OFFSET
    full = np.s_[mid-offset:mid+offset+1, mid-offset:mid+offset+1]
    controls = np.abs(scores[-len(anchors):, mid, mid] - anchors[:, 0])
    error = float(controls.max())
    comparable = error <= base.MAX_ANCHOR_ERROR
    for kind in ("same_role_group", "isolated_reference"):
        centres[kind], peaks[kind], diag[kind] = [], [], Counter()
    for i, (kind, nominal, refs) in enumerate(picks):
        d = diag[kind]
        d["observed_center"] += int(valid[i, mid, mid])
        if valid[i, mid, mid] and base.well_supported(surface, fields[i], valid[i], mid, mid, nominal, 0, 0):
            centres[kind].append(float(scores[i, mid, mid]))
        cells = nominal + base.offsets(mid)
        admissible = valid[i] & (cells//512 == nominal//512).all(axis=-1)
        masked = np.where(admissible, scores[i], -np.inf)
        supported = minimum_filter(admissible.astype("u1"), size=9, mode="constant", cval=0) > 0
        maximum = masked == maximum_filter(masked, size=9, mode="constant", cval=-np.inf)
        choices = np.argwhere((supported & maximum)[full]) - offset
        d["has_complete_peak"] += int(bool(len(choices)))
        if not len(choices):
            continue
        r, c = min(choices, key=lambda rc: (-masked[rc[0]+mid, rc[1]+mid], rc @ rc, *rc))
        xyz = groups.projected_xyz((nominal + [r, c])[None], geo, base)
        nearest = set(tree.query_ball_point(xyz, 200.)[0])
        if len(nearest) < (2 if kind == "same_role_group" else 1) or not nearest.issubset(refs):
            continue
        d["peak_roles_pass"] += 1
        if float(archived.query(xyz)[0][0]) <= 240.:
            continue
        d["peak_240m_old_interference_pass"] += 1
        if base.well_supported(surface, fields[i], valid[i], r+mid, c+mid, nominal, r, c):
            peaks[kind].append(float(scores[i, r+mid, c+mid]))
    return {
        "max_absolute_raw_anchor_error": error,
        "archived_anchors_with_actual_centre": int(valid[-len(anchors):, mid, mid].sum()),
        "archived_score_comparison_pass": comparable,
        "score_counts": {"centers": {k: bands(v, high) for k, v in centres.items()},
                         "peaks": {k: bands(v, high) for k, v in peaks.items()}} if comparable else None,
        "actual_candidate_diagnostics": {k: dict(v) for k, v in diag.items()},
    }


def run(project, root, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / p) for p in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    base = module("west_may11_below_high_admission/study.py")
    groups = module("west_may11_nonship_group_admission/study.py")
    wide = module("west_may11_nonship_group_wide/study.py").context(base)
    physical = module("west_may11_surface_admission/study.py")
    may = module("west_early_extreme_rank/may_maps.py")
    roles = module("west_early_extreme_rank/may_admission.py")
    surface = module("west_ground_background_surface/study.py")
    roles.libraries(root, project)
    api = may.libraries(root, project)
    api["torch"].set_num_threads(2)
    roster = roles.read(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    prior = base.load(base.PRIOR / "lock.json")
    high = prior["score_thresholds"]["high"]
    records = {}
    for day in DATES:
        records[day] = candidate_metadata(day, root, project, base, groups, may, roles, prior, roster, api)
        print(day, records[day][-1], flush=True)
    source, zone, geo, refs, tree, archived, calls, y, nominal, _ = records[DATES[0]]
    nearest = np.argsort(abs(calls[:, 0] - high), kind="stable")
    anchor_ids = np.r_[nearest[~y[nearest]][:2], nearest[y[nearest]][:1]]
    anchors = calls[anchor_ids]
    if len(anchors) != 3:
        raise ValueError("Missing exact archival anchors from both roles")
    picks, diagnostics = select(groups, base, calls, y, refs, geo, surface, api)
    grid = np.asarray([p[1] for p in picks], dtype="<i8").reshape(-1, 2)
    targets = np.vstack((np.column_stack((np.zeros(len(grid)), grid)), anchors))
    scene = wide.scene_for(may, targets, geo, api, zone)
    required = physical.requested_members(may, project, scene, source["product"], roster, api)
    base.write(output / "lock.json", {
        "protocol_sha256": base.digest(HERE / "PROTOCOL_ZH.md"),
        "dates": {d: v[-1] for d, v in records.items()}, "frozen_selection_geometry": diagnostics,
        "frozen_ground_grid_sha256": sha256(grid.tobytes()).hexdigest(), "original_high_threshold": high,
        "128_or_256_aperture_nominal_on_controls_count": int(nominal[anchor_ids].sum()),
        "required_charts": len(required), "original_control_count": len(anchors),
        "peak_search_grid_radius": wide.OFFSET, "new_score_read_before_lock": False,
    })
    print("Physical selection", diagnostics, "-- archived control count", len(anchors), flush=True)
    with patch.dict(physical.stream_requested.__globals__, {"DAY": DATES[0]}):
        physical_counts = physical.stream_requested(may, project, scene, required, api)
    fields, valid = wide.windows(scene, api["normalize"])
    scores = wide.cnn(project, root, may, api, fields)
    summary = measure(wide, groups, surface, geo, picks, tree, archived, fields, valid, scores, anchors, high)
    base.write(output / "results.json", {
        "actual_may14": summary, "physical_archive": physical_counts, "selection": diagnostics,
        "new_training_or_formal_scoring": False, "july06_new_score_readout": False,
    })
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="may14_hotspot_verify_", dir=HERE) as temp:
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
