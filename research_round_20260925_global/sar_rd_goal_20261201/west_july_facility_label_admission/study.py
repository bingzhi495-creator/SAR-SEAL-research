"""Audit fixed civil offshore landmarks near ordinary July training cutoffs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724")
GEO = PUBLIC / "west_facility_conditional"
CHART = PUBLIC / "west_chart_nonship_linkage"
FITTED = PUBLIC / "west_ground_background_surface"
ROLES = ("no_reference", "protected_ship_uncertain_or_external", "ambiguous_current_nonships",
         "same_date_nonship_already_in_fit", "same_date_nonship_unused")
WIDTHS = (.25, .50, 1.)
RADII = (50., 120., 200.)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def charts(chart, forward, measured):
    # The previous publication distinguishes the two predated notices and the bracketed site.
    projected = np.array([forward.transform(ld + lm / 60., ad + am / 60.)
                          for ld, lm, ad, am in (chart.CHARTS[name] for name in chart.PRIMARY)])
    return projected[measured.contains(measured.cells(projected), "train")]


def facilities(geography, source, forward, measured, day, expected):
    total, found = geography.catalogue(source, geography.civil_date(day))
    qualified = [(attributes, lon, lat) for attributes, lon, lat in found
                 if attributes["label"] == "oil" and attributes["label_confidence"] == "high"]
    coords = np.asarray([(lon, lat) for _, lon, lat in qualified], dtype=float).reshape(-1, 2)
    xy = np.column_stack(forward.transform(*coords.T))
    support = measured.contains(measured.cells(xy))
    time_mark = datetime.combine(geography.civil_date(day), datetime.min.time(), timezone.utc).timestamp() * 1000
    pad = 90 * 24 * 60 * 60 * 1000
    stable = np.asarray([a["structure_start_date"] <= time_mark - pad
                         and a["structure_end_date"] >= time_mark + pad for a, _, _ in qualified], dtype=bool)
    enough = support & stable
    receipt = {
        "date_spanning_bbox_rows": total, "exact_product_footprint_rows": len(found),
        "exact_product_footprint_high_oil": len(qualified), "high_oil_within_actual_observed_water": int(support.sum()),
        "high_oil_within_observed_water_spanning_90_days_both_ways": int(enough.sum()),
    }
    if any(expected[name] != value for name, value in receipt.items()):
        raise ValueError("The live archive did not reproduce the published ordinary facility footprint")
    return xy[enough & measured.contains(measured.cells(xy), "train")], receipt


def nearest(points, bank):
    return cKDTree(bank.reshape(-1, 2)).query(points)[0]


def states(neighbors, role, admitted, represented):
    statuses = []
    for ids in neighbors:
        if not len(ids):
            statuses.append(ROLES[0])
        elif np.any((role[ids] != 1) | ~admitted[ids]):
            statuses.append(ROLES[1])
        elif len(ids) != 1:
            statuses.append(ROLES[2])
        else:
            statuses.append(ROLES[3] if ids[0] in represented else ROLES[4])
    return np.asarray(statuses)


def counts(roles, eligible, known_support, neighbors, unique):
    counter = Counter(roles[eligible])
    accepted = int(np.count_nonzero(eligible & known_support & (roles == ROLES[4])))
    return {
        "candidates": int(eligible.sum()), "by_same_date_identity": {name: int(counter[name]) for name in ROLES},
        "readable_new_explicit_nonship_candidate_rows": accepted,
        "readable_new_unique_nonships": len({neighbors[i][0] for i in np.flatnonzero(
            eligible & known_support & unique & (roles == ROLES[4]))}),
    }


def by_study_scope(calls, high, ds, roles, support, neighbors, unique, recurrent):
    margin = calls[:, 0] - high
    report = {}
    for name, distances in ds.items():
        radius = {}
        for metres in RADII:
            near = distances <= metres
            all_score = counts(roles, near, support, neighbors, unique)
            both = counts(roles, near & recurrent, support, neighbors, unique)
            bins = {}
            for width in WIDTHS:
                bins[str(width)] = {}
                for side, use in (("below_cut", (margin >= -width) & (margin < 0)),
                                  ("at_or_above_cut", (margin >= 0) & (margin <= width))):
                    bins[str(width)][side] = {
                        "facility": counts(roles, near & use, support, neighbors, unique),
                        "facility_and_past_recurrence": counts(roles, near & use & recurrent,
                                                                support, neighbors, unique),
                    }
            radius[int(metres)] = {"all_scores": all_score, "all_scores_with_past_recurrence": both, "bands": bins}
        report[name] = radius
    return report


def inspect_day(r, data, project, reference, surface, record, day, high, expected):
    calls, distances, common, past, geobanks = record
    grid, refs, labels, admitted = reference.product_truth(data, project, day)
    candidates = reference.sphere(calls, grid)
    neighbors = cKDTree(refs).query_ball_point(candidates, 200.)
    unique = np.asarray([len(ids) == 1 for ids in neighbors])
    order, target, _ = r.engine.labelled(data, project, day, calls)
    chosen, target = order[target > 0], target[target > 0]
    union = np.logical_or.reduce([d <= max(RADII) for d in distances.values()])
    measured_rows = np.unique(np.r_[chosen, np.flatnonzero(union)])
    features, _ = surface.extract(r, data, day, calls[measured_rows], "train")
    support = np.zeros(len(calls), dtype=bool)
    support[measured_rows] = np.isfinite(features).all(axis=1)
    fit_rows, known = chosen[support[chosen]], target[support[chosen]]
    role = dict(ships=int((known == 2).sum()), explicit_nonship=int((known == 1).sum()))
    if role != expected or not unique[fit_rows].all():
        raise ValueError("Ordinary previously fitted reference set changed")
    known_ids = {neighbors[i][0] for i in fit_rows}
    if len(known_ids) != len(fit_rows) or any(labels[neighbors[i][0]] != y for i, y in zip(fit_rows, known)):
        raise ValueError("Previously fitted labels have changed reference identities")
    status = states(neighbors, labels, admitted, known_ids)
    primary = np.minimum(distances["dated_oil"], distances["independent_chart"])
    controls = {
        "catalogue_true_on_common_placement": np.where(common, distances["dated_oil"], np.inf),
        "catalogue_east_600m_on_common_placement": np.where(common, distances["east_600m"], np.inf),
    }
    data_record = by_study_scope(calls, high,
                                 {"dated_oil": distances["dated_oil"], "independent_chart": distances["independent_chart"],
                                  "either_primary_source": primary, **controls},
                                 status, support, neighbors, unique, past)
    fit = dict(original_confirmed_fit=role, measured_rows=len(measured_rows),
               historical_recurrence_candidates=int(past.sum()),
               observed_train_centres=len(calls),
               count_by_source_primary_50m={
                   name: entry[50]["all_scores"] for name, entry in data_record.items()
               }, scope=data_record, source_site_counts=geobanks)
    print(day, role, fit["source_site_counts"], fit["count_by_source_primary_50m"], flush=True)
    return fit, known == 2


def synthetic_check():
    arm = states([[], [0], [1], [0, 2], [0, 3], [0, 4], [2]], np.array([1, 2, 1, -1, 1]),
                 np.array([True, True, True, True, False]), {0})
    assert arm.tolist() == [ROLES[0], ROLES[3], ROLES[1], ROLES[2], ROLES[1], ROLES[1], ROLES[4]]


def run(project, data, output):
    synthetic_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / d) for d in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    surface = SimpleNamespace(**runpy.run_path(str(FITTED / "study.py")))
    reference = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_object_identity_factorization/inputs.py")))
    sampler = SimpleNamespace(**runpy.run_path(str(PUBLIC / "native_rd_parent_teacher/models.py")))
    georef = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_seed_consensus/early_reference.py")))
    geography = SimpleNamespace(**runpy.run_path(str(GEO / "catalog.py")))
    chart = SimpleNamespace(**runpy.run_path(str(CHART / "study.py")))
    historical = SimpleNamespace(**runpy.run_path(str(GEO / "history.py")))
    previous = load(GEO / "catalog.json")
    past = historical.catalogue(project)
    provenance = geography.provenance()
    for key in ("item_modified_utc", "service_edit_utc"):
        if provenance[key] != previous["catalogue"][key]:
            raise ValueError("The published catalogue version changed")
    high = load(PUBLIC / "west_july_association_radius/lock.json")["fixed_cuts"]["high"]
    fit_lock = load(FITTED / "lock.json")["training"]
    records, hashes = {}, {}
    for day in DAYS:
        calls = r.engine.open_bank(data, project, day, "train").calls
        np.testing.assert_array_equal(calls, geography.read_calls(data, day)["train"])
        source = georef.read(project / georef.SCENE_FILES[day])["product"]
        grid = georef.recover_grid(project, data, day, source)
        center = grid.origin + 20. * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5))
        original_grid = geography.Support(data, day, grid.origin)
        xy = calls[:, 1:].astype(int)
        if not original_grid.contains(xy, "train").all():
            raise ValueError("Candidate outside the fixed training scope")
        forward = Transformer.from_crs(4326, 32600 + grid.zone, always_xy=True)
        sites, receipt = facilities(geography, source, forward, original_grid, day, previous["days"][day])
        hydro = charts(chart, forward, original_grid)
        offset = xy + [0, 30]
        observed = original_grid.contains(offset, "train") & (
            original_grid.contains(xy[:, None, :] + geography.NEIGHBORS, "train")
            == original_grid.contains(offset[:, None, :] + geography.NEIGHBORS, "train")
        ).all(axis=1)
        recur = historical.veto(past, grid(calls[:, 1], calls[:, 2]))
        ds = {"dated_oil": nearest(center, sites), "independent_chart": nearest(center, hydro),
              "east_600m": nearest(center + [600., 0.], sites)}
        records[day] = calls, ds, observed, recur, {
            "high_confidence_oil_sites_with_date_bracket_in_train": len(sites),
            "independent_charts_with_observed_center_in_train": len(hydro),
            "all_search_footprint_catalogue_replay": receipt,
        }
        hashes[day] = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
        print(day, len(calls), len(sites), len(hydro), int(recur.sum()), flush=True)
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "training_candidate_digests": hashes, "frozen_high": high, "margin_widths": WIDTHS,
        "operating_facility_radius_m": 50, "historical_identity_dates": historical.HISTORY,
        "provenance": provenance,
        "current_train_reference_roles_read_before_lock": False, "late_references_read": False,
    })
    comparisons, exact_fit = {}, []
    for day in DAYS:
        result, labels = inspect_day(r, data, project, reference, surface, records[day], day, high,
                                     fit_lock["train_by_date"][day])
        comparisons[day] = result
        exact_fit.append(labels)
    y = np.concatenate(exact_fit)
    for seed, receipt in fit_lock["exposure"].items():
        steps = sampler.balanced_batches(y, int(seed), fit_lock["updates"], fit_lock["batch_size"])
        if sha256(steps.astype("<i8", copy=False).tobytes()).hexdigest() != receipt["batch_indices_sha256"]:
            raise ValueError("Exact previously used labels did not reproduce the archived fit order")
    write(output / "results.json", {
        "days": comparisons, "all_three_prior_fit_batch_indices_reproduced": True,
        "late_reference_read": False, "unknowns_entered_negative_training": False,
        "new_training_run": False, "formal_confirmation_scored": False,
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="july_facility_replay_", dir=HERE) as tmp:
            fresh = Path(tmp)
            run(a.project, a.data, fresh)
            names = ("lock.json", "results.json")
            if any((fresh / name).read_bytes() != (HERE / name).read_bytes() for name in names):
                raise ValueError("Independent anonymous aggregate differs")
        write(HERE / "verification.json", {"byte_identical_independent_replay": True, "synthetic_controls_passed": True,
                                            "sha256": {n: digest(HERE / n) for n in (*names, "study.py")}})
    else:
        run(a.project, a.data, HERE)


if __name__ == "__main__":
    main()
