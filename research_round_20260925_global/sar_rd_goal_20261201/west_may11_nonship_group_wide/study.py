"""Widen only the same six prelocked May11 group peak searches."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREVIOUS = PUBLIC / "west_may11_nonship_group_admission"
WIDE_RADIUS = 6


def context(geometry):
    """Load a fresh local copy of the same projection and normalization helpers."""
    raw = runpy.run_path(str(PUBLIC / "west_may11_below_high_admission" / "study.py"))
    field = geometry.RADIUS + WIDE_RADIUS
    settings = {"FIELD": field, "CONTEXT": field + geometry.NORM, "OFFSET": WIDE_RADIUS}
    # The unchanged indexing helpers share these constants inside their private namespace.
    raw["scene_for"].__globals__.update(settings)
    raw.update(settings)
    return SimpleNamespace(**raw)


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    primary = SimpleNamespace(**runpy.run_path(str(PREVIOUS / "study.py")))
    base = primary.load_method("west_may11_below_high_admission/study.py")
    may = primary.load_method("west_early_extreme_rank/may_maps.py")
    roles = primary.load_method("west_early_extreme_rank/may_admission.py")
    physical = primary.load_method("west_may11_surface_admission/study.py")
    surface = primary.load_method("west_ground_background_surface/study.py")
    roles.libraries(data, project)
    api = may.libraries(data, project)
    api["torch"].set_num_threads(2)
    with np.load(may.ordinary(data / "early_native_candidate_pool" / f"{base.DAY}_train.npz"),
                 allow_pickle=False) as arrays:
        calls, labels, nominal = arrays["calls"], arrays["is_ship"], arrays["nominal"]
    previous_lock = base.load(PREVIOUS / "lock.json")
    high = previous_lock["score_cut"]
    anchors = calls[(~labels) & nominal & (calls[:, 0] >= high) & (calls[:, 0] <= high+.25)]
    signature = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
    if len(anchors) != previous_lock["preselected_archived_controls"] or signature != previous_lock[
            "archived_candidate_bank_sha256"]:
        raise ValueError("Archive controls or call pool differs")
    roster = roles.read(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    source, water, _, zone, origin, inverse = roles.recover_domain(project, base.DAY, roster)
    forward = api["transformer"].from_crs(4326, zone, always_xy=True).transform
    geo = api["transform"](forward, water), origin, inverse, forward
    refs, _ = roles.references(project, source, water)
    picks, counts, tree, archived = primary.choose(calls, labels, refs, geo, surface, api, base)
    grid = np.array([item[1] for item in picks], dtype="<i8")
    if counts != previous_lock["geometry_selection"] or sha256(grid.tobytes()).hexdigest() != previous_lock[
            "frozen_study_grid_sha256"]:
        raise ValueError("Group centre selection differs")
    wide = context(base)
    targets = np.vstack((np.column_stack((np.zeros(len(grid)), grid)), anchors))
    scene = wide.scene_for(may, targets, geo, api, zone)
    required = physical.requested_members(may, project, scene, source["product"], roster, api)
    base.write(output / "lock.json", {
        "protocol_sha256": base.digest(HERE / "PROTOCOL_ZH.md"),
        "original_lock_sha256": base.digest(PREVIOUS / "lock.json"),
        "original_results_sha256": base.digest(PREVIOUS / "results.json"),
        "original_group_selection_exact": True, "groups": len(picks), "old_score_controls": len(anchors),
        "original_score_cut": high, "local_chart_count": len(required),
        "two_peak_radius_in_20m_cells": [base.OFFSET, WIDE_RADIUS],
        "reconstruction_width_20m_cells": 2*wide.CONTEXT+1,
        "new_score_read_before_lock": False,
    })
    print("Wider geometry prelocked:", len(picks), "groups,", len(required), "local charts", flush=True)
    archive = physical.stream_requested(may, project, scene, required, api)
    field, valid = wide.windows(scene, api["normalize"])
    score = wide.cnn(project, data, may, api, field)
    narrow = SimpleNamespace(**(vars(wide) | {"OFFSET": base.OFFSET}))
    old = primary.measure(narrow, surface, geo, picks, tree, archived, field, valid, score, anchors, high)
    new = primary.measure(wide, surface, geo, picks, tree, archived, field, valid, score, anchors, high)
    reference = base.load(PREVIOUS / "results.json")["admission"]
    serial = json.loads(json.dumps(old, allow_nan=False))
    disagreements = [k for k, v in reference.items()
                     if k != "archived_control_max_raw_score_error" and serial[k] != v]
    exact = not disagreements
    if not exact or not all(m["archived_same_raw_score_gate_passed"] for m in (old, new)):
        gate_error = [m["archived_control_max_raw_score_error"] for m in (old, new)]
        raise ValueError(f"Narrow mismatched fields {disagreements}; score anchor errors {gate_error}")
    base.write(output / "results.json", {
        "original_narrow_counts_exact": exact, "narrow": old, "wide": new, "physical_archive": archive,
        "new_training_or_formal_scoring": False, "full_scene_candidate_generation_or_nms": False,
    })
    print(new, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="may_wide_verify_", dir=HERE) as temp:
            fresh = Path(temp)
            run(args.project, args.data, fresh)
            names = ("lock.json", "results.json")
            if any((fresh / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent wider replay disagrees")
        base = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_may11_below_high_admission" / "study.py")))
        base.write(HERE / "verification.json", {"byte_identical_independent_replay": True,
                   "sha256": {n: base.digest(HERE / n) for n in (*names, "study.py")}})
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
