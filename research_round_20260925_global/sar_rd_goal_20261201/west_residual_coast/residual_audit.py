"""Audit the mandatory raw-rank residual after ideal historical/facility suppression."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
FACILITY = PUBLIC / "west_facility_conditional"
sys.path[:0] = [str(PUBLIC), str(FACILITY), str(PUBLIC / "west_budget_recovery")]

from west_budget_recovery.replay import SCOPES, audit, scene_for
from west_facility_conditional.catalog_ceiling import catalog_ceiling
from west_facility_conditional.history import two_dates
from west_native_window_transfer.bounds import CandidateBank


DAYS = ("20200824", "20200910")
EXTRA = ("explicit_nonship", "unmatched", "duplicate")
RADII = (50, 60, 100, 120, 180, 200, 500, 1000, 2000)
PRIOR = "ideal_union_120m_and_two_day_history"


def geography_counts(gs, ne, optical):
    return dict(
        count=len(gs),
        gshhg_sign={
            "land": int((gs < 0.).sum()), "boundary": int((gs == 0.).sum()), "water": int((gs > 0.).sum())
        },
        gshhg_abs_within_m={str(r): int((np.abs(gs) <= r).sum()) for r in RADII},
        gshhg_water_within_m={str(r): int(((gs > 0.) & (gs <= r)).sum()) for r in RADII},
        map_land_disagreement=int(np.count_nonzero((gs < 0.) != (ne < 0.))),
        both_map_land=int(np.count_nonzero((gs < 0.) & (ne < 0.))),
        optical=None if optical is None else {name: int((optical == name).sum()) for name in
                                            ("dry", "wet", "ambiguous", "missing")},
        optical_dry_and_gshhg_land=(None if optical is None else int(np.count_nonzero(
            (optical == "dry") & (gs < 0.)))),
    )


def read_array(data, folder, day, name):
    return np.load(audit.ordinary(data / folder / f"{day}_{name}.npz"), allow_pickle=False)


def facility_arrays(data, project):
    """Recover only the required two acquisition scopes from the published snapshot."""
    from west_facility_conditional import catalog
    try:
        from pyproj import Transformer
    except ModuleNotFoundError:
        class Transformer:
            @staticmethod
            def from_crs(source, target, *, always_xy):
                if (source, target, always_xy) != (4326, 32631, True):
                    raise ValueError("The existing numerical projection handles the two late zone-31 scenes.")
                return SimpleNamespace(transform=audit.utm)

    receipt = audit.read(FACILITY / "catalog.json")
    available = {}
    missing = []
    for day in DAYS:
        path = data / FACILITY.name / f"{day}_catalog.npz"
        if path.is_file():
            with read_array(data, FACILITY.name, day, "catalog") as cache:
                available[day] = {name: cache[name] for s in SCOPES for name in
                                  (f"{s}_calls", f"{s}_distance_m")}
        else:
            missing.append(day)
    if missing:
        sys.path[:0] = [str(audit.ordinary(project / "tools_local")), str(project)]
        if catalog.provenance() != receipt["catalogue"]:
            raise ValueError("The facility service version differs from the published receipt.")

        def recover(day):
            product = audit.read(project / f"later_acquisitions/{day}/reference.json")["product"]
            snapshot = catalog.catalogue(product, catalog.civil_date(day))
            values, counts = catalog.assemble(data, project, day, snapshot, Transformer)
            expected = receipt["days"][day]
            for name in ("exact_product_footprint_rows", "exact_product_footprint_high_oil",
                         "high_oil_within_actual_observed_water", "scopes"):
                if counts[name] != expected[name]:
                    raise ValueError(f"Facility reconstruction differs for {day} {name}.")
            return {name: values[name] for s in SCOPES for name in (f"{s}_calls", f"{s}_distance_m")}

        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            available.update(zip(missing, pool.map(recover, missing), strict=True))
    return available


def optical_centers(data, day, scope, calls):
    path = data / HERE.name / f"{day}_optical.npz"
    if not path.is_file():
        return None
    with read_array(data, HERE.name, day, "optical") as sample:
        np.testing.assert_array_equal(calls, sample[f"{scope}_calls"])
        clear = sample[f"{scope}_annual_clear_count"][:, 0]
        frequency = sample[f"{scope}_annual_frequency"][:, 0]
    valid = np.isfinite(frequency) & (clear >= 0)
    strong = valid & (clear >= 5)
    result = np.full(len(calls), "missing", dtype="U9")
    result[valid] = "ambiguous"
    result[strong & (frequency <= .05)] = "dry"
    result[strong & (frequency >= .95)] = "wet"
    return result


def read_geography(data, day, scope, calls):
    with read_array(data, HERE.name, day, "coast") as coast:
        np.testing.assert_array_equal(calls, coast[f"{scope}_calls"])
        gs = coast[f"{scope}_gshhg_ocean_signed_m"]
        ne = coast[f"{scope}_ne_signed_m"]
    optical = optical_centers(data, day, scope, calls)
    options = {
        "gshhg_land": gs < 0.,
        "gshhg_deep_60m_land": gs <= -60.,
        "gshhg_abs_edge_180m": np.abs(gs) <= 180.,
        "gshhg_land_or_water_within_200m": gs <= 200.,
        "gshhg_land_or_water_within_1000m": gs <= 1000.,
        "both_maps_land": (gs < 0.) & (ne < 0.),
    }
    if optical is not None:
        options["optical_dry_and_gshhg_land"] = (optical == "dry") & (gs < 0.)
    with read_array(data, HERE.name, day, "rd_template") as template:
        np.testing.assert_array_equal(calls, template[f"{scope}_calls"])
        ready = template[f"{scope}_ready"]
        penalty = template[f"{scope}_penalty"][:, 0]
    options["gshhg_template_common_measured"] = ready
    options["gshhg_template_positive_penalty"] = ready & (penalty > 0.)
    return gs, ne, optical, options


def at_target(summary, ships):
    point = next(row for row in summary["minimum_extra_curve"] if row["ships"] >= ships)
    roles = point["mandatory_roles"]
    return dict(ships=point["ships"], threshold=point["threshold"],
                extra_by_role=roles, benchmark_extra=sum(roles[k] for k in EXTRA))


def audit_scope(data, project, scope, facility, published):
    area, denominator = SCOPES[scope]
    target = (4 * denominator + 4) // 5
    prior = published["at_target_recall"]
    cutoff = prior["threshold"]
    prepared, geography, named, zeros = {}, {}, {}, {}
    for day in DAYS:
        bank = facility[day]
        full = bank["full_calls"]
        calls = bank[f"{scope}_calls"]
        origin = audit.origin(data, day, full)
        refs = audit.references(project, data, day, origin)[scope]
        scene = scene_for(calls, refs, origin)
        independent = bank[f"{scope}_distance_m"] <= 120.
        original_union = independent | two_dates(project, scene.positions)
        if original_union.sum() != published["bank_geometry"][day]["support"]:
            raise ValueError(f"Published facility/history union size mismatch for {day} {scope}.")
        gs, ne, optical, coast = read_geography(data, day, scope, calls)
        mandatory = (calls[:, 0] >= cutoff) & ~original_union
        marks = scene.mark(calls[mandatory])
        role = np.full(len(calls), "", dtype="U16")
        for _, item, _, idx in marks:
            role[idx] = item
        named[day] = Counter(role[mandatory])
        groups = {name: role == name for name in EXTRA}
        groups["mandatory_ship_alarm"] = role == "tp"
        geography[day] = {name: geography_counts(gs[rows], ne[rows], optical[rows] if optical is not None else None)
                          for name, rows in groups.items()}
        prepared[day] = (calls, original_union, scene.neighbors, len(refs), coast)
        zeros[day] = np.zeros(len(calls), dtype=bool)

    def frontier(name):
        pool = {}
        for day, (calls, original_union, neighbors, n, shore_masks) in prepared.items():
            modified = original_union if name is None else original_union | shore_masks[name]
            pool[day] = CandidateBank(calls[:, 0], modified, neighbors, n)
        report = catalog_ceiling(pool, zeros, int(area // 1000), {})
        states = report["retrospective"]["benchmark"]
        return dict(at_target=at_target(report, target), area=states["area"],
                    area_and_precision90=states["area_and_precision90"],
                    adjustable_by_day={day: int(bank.adjustable.sum()) for day, bank in pool.items()})

    base = frontier(None)
    if base["at_target"] != prior:
        raise ValueError(f"The published role geometry did not reproduce for {scope}.")
    mark_counts = sum(named.values(), Counter())
    if any(mark_counts[role] != prior["extra_by_role"][role] for role in EXTRA):
        raise ValueError(f"Fixed-order roles differ from the ideal mandatory count for {scope}.")
    options = set.intersection(*(set(row[-1]) for row in prepared.values()))
    return dict(reference_ships=denominator, area_km2=area, extra_budget=int(area // 1000),
                common_cutoff=cutoff, baseline=base, canonical_mandatory_extra=prior["extra_by_role"],
                by_day=geography, additional_coast_support={name: frontier(name) for name in sorted(options)})


def run(data, project, lock_path):
    lock_path = audit.ordinary(lock_path)
    lock_contents = lock_path.read_bytes()
    lock = json.loads(lock_contents)
    if lock.get("late_labels_before_freeze") is not False:
        raise ValueError("Expected the new coast calibration lock before late object references.")
    old = audit.read(FACILITY / "ceiling.json")["scopes"]
    facility = facility_arrays(data, project)
    results = {scope: audit_scope(data, project, scope, facility, old[scope]["cases"][PRIOR])
               for scope in SCOPES}
    return dict(coast_lock_sha256=sha256(lock_contents).hexdigest(),
                geographic_other_arms_are_oracle_sensitivity=True,
                duplicate_geography_uses_original_order_representative=True,
                water_mask_and_candidate_bank_unchanged=True,
                optical_dry_threshold=dict(annual_clear_at_least=5, annual_frequency_at_most=.05),
                optical_wet_threshold=dict(annual_clear_at_least=5, annual_frequency_at_least=.95),
                formal_confirmation_scored=False, scopes=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("lock", type=Path)
    args = parser.parse_args()
    result = run(args.data.absolute(), args.project.absolute(), args.lock.absolute())
    output = HERE / "residual_audit.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for scope, summary in result["scopes"].items():
        print(scope, summary["canonical_mandatory_extra"], summary["common_cutoff"], flush=True)
