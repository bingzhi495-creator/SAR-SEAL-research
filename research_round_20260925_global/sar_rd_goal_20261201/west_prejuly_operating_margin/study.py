"""Reassociate recorded early training candidates and audit raw score margins."""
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
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
POOL = PUBLIC / "early_native_candidate_pool"
DATES = ("20200511", "20200514", "20200706")
MAY_GEOMETRY = PUBLIC / "west_early_extreme_rank" / "may_admission.py"
WIDTHS = (.25, .50, 1.)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def pools(mask, y, nominal):
    return {
        "known_ship": int((mask & y).sum()), "explicit_nonship": int((mask & ~y).sum()),
        "nominal_aperture_ship": int((mask & y & nominal).sum()),
        "nominal_aperture_explicit_nonship": int((mask & ~y & nominal).sum()),
    }


def bands(scores, labels, nominal, cuts):
    margins = {}
    for name, threshold in cuts.items():
        offset = scores - threshold
        margins[name] = {}
        for width in WIDTHS:
            below = (offset >= -width) & (offset < 0.)
            above = (offset >= 0.) & (offset <= width)
            margins[name][str(width)] = {
                "saved_below_cut": pools(below, labels, nominal),
                "saved_at_or_above_cut": pools(above, labels, nominal),
            }
    return margins


def verify_roles(project, day, calls, y, domain, charts):
    from pyproj import Geod
    from shapely import intersects_xy
    from score_ground import xyz

    # This previously verified function also reconstructs the identical nearby date
    # format when the registered secondary acquisition slot is July 6.
    with patch.dict(domain.recover_domain.__globals__, {"DAYS": (DATES[0], DATES[1] if day == DATES[0] else day)}):
        source, water, area, zone, origin, inverse = domain.recover_domain(project, day, charts)
    known, official_counts = domain.references(project, source, water)
    xy = origin + 20. * (calls[:, [2, 1]] + .5) * [1., -1.]
    lon, lat = inverse.transform(*xy.T)
    if not intersects_xy(water, lon, lat).all():
        raise ValueError("An admitted candidate is outside actual ordinary sea domain geometry")
    points = np.stack([xyz(a, b) for a, b in zip(lat, lon, strict=True)])
    roles, event_xyz = zip(*known, strict=True)
    references = np.asarray(event_xyz)
    close = cKDTree(references).query_ball_point(points, 200.)
    if any(len(group) != 1 for group in close):
        raise ValueError("A source candidate has no unique definite label")
    selected = np.array([group[0] for group in close])
    assigned = np.asarray(roles)[selected]
    if len(set(selected)) != len(selected) or not np.all(assigned == np.where(y, "ship", "nonship")):
        raise ValueError("The stored retained labels do not reproduce independent official identities")
    rx, ry, rz = references.T
    rlon = np.rad2deg(np.arctan2(ry, rx))
    rlat = np.rad2deg(np.arctan2(rz, np.hypot(rx, ry)))
    shape = (len(calls), len(references))
    _, _, distances = Geod(ellps="WGS84").inv(np.broadcast_to(lon[:, None], shape),
                                             np.broadcast_to(lat[:, None], shape),
                                             np.broadcast_to(rlon, shape),
                                             np.broadcast_to(rlat, shape))
    within = distances <= 200.
    if not ((within.sum(1) == 1) & within[np.arange(len(calls)), selected]).all():
        raise ValueError("WGS84 recount changes an accepted official identity")
    return {"original_upstream_partition": source["upstream_partition"], "known_candidate_count": len(selected),
            "ellipsoidal_agreements": len(selected), "ordinary_epsg": zone, "continuous_sea_area_km2": round(area, 8),
            "whole_water_public_reference_roles": dict(official_counts),
            "maximum_matching_distance_m": round(float(distances[np.arange(len(calls)), selected].max()), 2)}


def self_check():
    q = bands(np.array([2., 3., 3.25, 3.26]), np.array([True, False, True, False]),
              np.array([True, True, True, False]), {"high": 3.})["high"]
    assert q["0.25"]["saved_at_or_above_cut"] == {
        "known_ship": 1, "explicit_nonship": 1, "nominal_aperture_ship": 1, "nominal_aperture_explicit_nonship": 1,
    }
    assert q["1.0"]["saved_below_cut"]["known_ship"] == 1


def run(project, data, output):
    self_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / p) for p in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    domain = SimpleNamespace(**runpy.run_path(str(MAY_GEOMETRY)))
    domain.libraries(data, project)
    base = load(PUBLIC / "paired_dense_teacher/thresholds.json")["locks"]["ordinary"]
    aligned = load(PUBLIC / "dense_polar_channels/thresholds.json")["locks"]["aligned"]
    cuts = load(PUBLIC / "west_july_association_radius/lock.json")["fixed_cuts"]
    for key, name in (("high", "cal_recall80"), ("strict", "cal_strict")):
        if cuts[key] != aligned[name] or cuts[key] != base[name]:
            raise ValueError("The published ordinary score gates are not identical")
    signatures, calls_by_day, prior = {}, {}, {}
    for day in DATES:
        path = domain.ordinary(data / POOL.name / f"{day}_train.npz")
        prior[day] = load(POOL / f"admission_{day}.json")
        blind = load(POOL / f"blind_{day}.json")
        with np.load(path, allow_pickle=False) as arrays:
            calls = arrays["calls"]
        if (calls.ndim != 2 or calls.shape[1] != 3 or not np.isfinite(calls).all()
                or np.any(calls[:, 0] < cuts["high"]) or np.any(np.diff(calls[:, 0]) > 0)
                or prior[day]["threshold"] != cuts["high"] or blind["proposal_model_seeds"] != [271, 619]
                or prior[day]["model_previously_saw_other_blocks_on_same_acquisition"]):
            raise ValueError("The preserved original raw candidate bank or admitted threshold changed")
        np.testing.assert_array_equal(calls[:, 1:], calls[:, 1:].astype(int))
        signatures[day] = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
        calls_by_day[day] = calls
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"), "ordinary_candidate_sha256": signatures,
        "date_proposal_seeds": [271, 619], "score_thresholds": cuts, "margin_widths": WIDTHS,
        "current_identity_roles_read_before_lock": False, "formal_confirmation_accessed": False,
        "prior_source_code_sha256": {
            "infer.py": digest(PUBLIC / "west_echo_only_route/infer.py"),
            "early_build.py": digest(POOL / "build.py"),
            "reference": digest(MAY_GEOMETRY),
        },
    })
    mapping = domain.read(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    all_scores, all_y, all_nominal, days = [], [], [], {}
    for day in DATES:
        archive = domain.ordinary(data / POOL.name / f"{day}_train.npz")
        with np.load(archive, allow_pickle=False) as arrays:
            y, nominal, features = (arrays[key] for key in ("is_ship", "nominal", "features"))
        calls = calls_by_day[day]
        if (y.dtype != bool or nominal.dtype != bool or len(calls) != len(y)
                or nominal.shape != y.shape or features.shape != (len(calls), 4) or not np.isfinite(features).all()):
            raise ValueError("Unexpected retained native feature or identity schema")
        check = verify_roles(project, day, calls, y, domain, mapping)
        summary = pools(np.ones(len(y), dtype=bool), y, nominal)
        note = prior[day]
        for name in ("ship", "explicit_nonship"):
            field = "known_ship" if name == "ship" else name
            if summary[field] != note["admitted_roles"][name] or summary[f"nominal_aperture_{field.removeprefix('known_')}"] != note[
                    "nominal_admitted_roles"][name]:
                raise ValueError("Number admitted or physically supported differs from prior annual audit")
        visible_before = note["supported_visible_references"]["nonship"]
        excluded_possible = visible_before - summary["explicit_nonship"]
        if excluded_possible < 0:
            raise ValueError("Bad geometry capacity arithmetic")
        days[day] = {
            **check,
            "retained_known_and_nominal": summary,
            "registered_visible_nonship_reference_count": visible_before,
            "visible_known_nonship_reference_count_outside_archive_upper_bound": excluded_possible,
            "ordinary_blind_complete_candidate_file_present": (data / POOL.name / f"{day}_blind.npz").is_file(),
            "confirmed_features": "previous independent 13-point native dual-pol archive, four measured readouts",
            "ground_surface_33x33_inputs_measured_for_this_audit": False,
            "fixed_raw_score_bands": bands(calls[:, 0], y, nominal, cuts),
        }
        all_scores.append(calls[:, 0])
        all_y.append(y)
        all_nominal.append(nominal)
        print(day, summary, days[day]["fixed_raw_score_bands"]["high"], flush=True)
    totals = {
        "May_only": bands(*[np.concatenate(rows[:2]) for rows in (all_scores, all_y, all_nominal)], cuts),
        "May_and_July06": bands(*[np.concatenate(rows) for rows in (all_scores, all_y, all_nominal)], cuts),
    }
    write(output / "results.json", {
        "dates": days, "combined_groups": totals, "inputs_censored_below_raw_high": True,
        "retrained_or_reran_proposal_detector": False, "formal_confirmation_scored": False,
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="early_margin_verify_", dir=HERE) as tmp:
            fresh = Path(tmp)
            run(a.project, a.data, fresh)
            files = ("lock.json", "results.json")
            if any((fresh / n).read_bytes() != (HERE / n).read_bytes() for n in files):
                raise ValueError("Independent reconstruction changed staged aggregates")
        write(HERE / "verification.json", {"byte_identical_independent_replay": True, "synthetic_controls_passed": True,
                                            "sha256": {n: digest(HERE / n) for n in (*files, "study.py")}})
    else:
        run(a.project, a.data, HERE)


if __name__ == "__main__":
    main()
