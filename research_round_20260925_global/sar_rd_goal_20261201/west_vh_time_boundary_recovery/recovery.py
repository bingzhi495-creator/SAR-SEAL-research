"""Audit and expand physical VH support on the current inherited RD shortlist."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
for folder in ("west_rd_verified_nonship_neighbors", "west_short_vh_guard_iq_prediction", "west_short_vh_support"):
    sys.path.insert(0, str(PUBLIC / folder))
import neighbors

WINDOWS = {
    "center64": (64, 17),
    "center48": (48, 17),
    "center32_narrow": (32, 9),
}
MAX_SHIFT = 16
EXTRA_BUDGET = 3
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def window_valid(waves):
    rows, half, cols = len(waves), waves.shape[1] // 2, waves.shape[2]
    mid = cols // 2
    target = waves[..., mid - 1:mid + 2].reshape(rows, 2, half, 3)
    side = {9: 2, 17: 5}[cols]
    guard = np.concatenate((waves[..., :side], waves[..., -side:]), axis=2)
    return (
        np.isfinite(waves).all(axis=(1, 2))
        & np.any(target != 0, axis=(2, 3)).all(axis=1)
        & np.any(guard != 0, axis=(1, 2))
    )


def threshold_floor(scores, count):
    if len(scores) <= count:
        return None
    n = len(scores) - count - 1
    return float(np.partition(scores, n)[n])


def measured(raw, t, x, obligation):
    available = np.zeros(len(t), bool)
    keep = np.flatnonzero(obligation)
    for start in range(0, len(keep), 64):
        subset = keep[start:start + 64]
        values = raw[t[subset, :, None], x[subset, None, :]]
        available[subset] = window_valid(values)
    return available


def windows(r, project, data, day, calls, guard):
    world, lon, lat, zone = guard["ground_positions"](r, project, data, day, calls[:, 1:].astype(int))
    specs = guard["window_parts"]
    stages = {k: np.zeros(len(calls), bool) for k in (
        "footprint", "center", "time_axis", "range_axis", "both_axes_same_chip", "rectangle")}
    support = {k: np.zeros(len(calls), bool) for k in (*WINDOWS, "shift64")}
    minimum_shift = np.full(len(calls), MAX_SHIFT + 1)
    inputs = guard["chip_centers"](r, guard["BASE"].source_dir(project, day), day, world, lon, lat, zone)
    for raw, geo, candidate, _, center, column in inputs:
        stages["footprint"][candidate] = True
        inside = geo.valid(center, column)
        ids, middle, distance = candidate[inside], center[inside], column[inside]
        stages["center"][ids] = True
        for key, shape in WINDOWS.items():
            t, x, time_ok, range_ok, rectangle = specs(geo, middle, distance, *shape)
            if key == "center64":
                for status, active in (("time_axis", time_ok), ("range_axis", range_ok),
                                       ("both_axes_same_chip", time_ok & range_ok), ("rectangle", rectangle)):
                    stages[status][ids[active]] = True
            valid = measured(raw, t, x, rectangle & ~support[key][ids])
            support[key][ids[valid]] = True
            if key == "center64":
                minimum_shift[ids[valid]] = 0
        for magnitude in range(1, MAX_SHIFT + 1):
            for offset in (-magnitude, magnitude):
                take = minimum_shift[ids] > magnitude
                if not take.any():
                    break
                t, x, _, _, rectangle = specs(geo, middle[take] + offset, distance[take], *WINDOWS["center64"])
                caught = ids[take][measured(raw, t, x, rectangle)]
                minimum_shift[caught] = magnitude
    support["shift64"] = minimum_shift <= MAX_SHIFT
    return stages, support, minimum_shift


def classified(mask, roles):
    return {k: int(np.count_nonzero(mask & (roles == k))) for k in ROLES}


def explain(stages, centered, raw_pass, roles):
    states = np.select([
        ~raw_pass,
        ~stages["footprint"],
        ~stages["center"],
        ~stages["time_axis"] & ~stages["range_axis"],
        ~stages["time_axis"],
        ~stages["range_axis"],
        ~stages["both_axes_same_chip"],
        ~stages["rectangle"],
        ~centered,
    ], [
        "raw_gate", "footprint", "native_center", "both_axes",
        "time_axis", "range_axis", "different_chips", "rectangle", "samples"
    ], default="current_readout")
    return {str(state): classified(states == state, roles) for state in np.unique(states)}


def read_day(r, project, data, day, frame, cut, guard):
    graph, sources, _ = frame
    base = sources["stacked"]
    original = r.engine.original(data, day, "full")
    np.testing.assert_array_equal(base[:, 1:], original[:, 1:])
    above = base[:, 0] >= cut
    raw_pass = original[above, 0] >= r.CUT
    stages, support, shifts = windows(r, project, data, day, original[above], guard)
    check = guard["measure"](r, project, data, day, original[above])
    np.testing.assert_array_equal(np.isfinite(check).all(axis=1), support["center64"])
    names = {
        "current_double_gate": raw_pass & support["center64"],
        "center64_one_gate": support["center64"],
        "shift64_one_gate": support["shift64"],
        "center48_or_64": support["center64"] | support["center48"],
        "center32_or_64": support["center64"] | support["center32_narrow"],
        "joint_one_gate": np.logical_or.reduce(list(support.values())),
    }
    high_roles = {i: tag for score, tag, _, i in graph.mark(base) if score >= cut}
    ordered = np.array([graph.order[tuple(q)] for q in base[above, 1:]], dtype=int)
    if set(ordered) != set(high_roles) or len(ordered) != int(above.sum()):
        raise ValueError("Inherited above-threshold role assignments do not cover every candidate.")
    roles = np.array([high_roles[i] for i in ordered])
    survey = dict(original_roles=classified(np.ones(len(roles), bool), roles),
                  original_missing_reasons=explain(stages, support["center64"], raw_pass, roles),
                  shift64_nonzero_offset=classified((shifts > 0) & (shifts <= MAX_SHIFT), roles),
                  variant={name: {"has_measurement": classified(used, roles),
                                  "remaining": classified(~used, roles)}
                           for name, used in names.items()})

    ship_refs = np.fromiter((bool(graph.neighbors[graph.order[tuple(q)]][0]) for q in base[:, 1:]), bool)
    other = np.array([graph.neighbors[graph.order[tuple(q)]][1] for q in base[:, 1:]])
    masks = {}
    for name, used in names.items():
        m = np.zeros(len(base), bool)
        m[above] = used
        masks[name] = m
    states = dict(base=base, graph=graph, masks=masks, known=(~ship_refs & (other == "explicit_nonship")),
                  unmatched=(~ship_refs & (other == "unmatched")), ship=ship_refs)
    print(day, survey["original_missing_reasons"], flush=True)
    return survey, states


def limits(states, candidate_masks, cut, capacity):
    report = {}
    for name in candidate_masks:
        choices = []
        by_day = {}
        for day, row in states.items():
            mask = row["masks"][name]
            fixed = (row["base"][:, 0] >= cut) & ~mask
            forced_ship = fixed & row["ship"]
            by_day[day] = dict(
                explicit_nonship=int((fixed & row["known"]).sum()),
                unmatched=int((fixed & row["unmatched"]).sum()),
                unavoidable_repeats=int(forced_ship.sum()) - int(capacity(row["graph"], row["base"], forced_ship)),
                possible_match_upper=int(capacity(row["graph"], row["base"], row["base"][:, 0] >= cut)),
            )
            choices.append((row, ~mask))
        at_cut = {role: sum(d[role] for d in by_day.values()) for role in next(iter(by_day.values()))}
        at_cut["forced_extra"] = sum(at_cut[k] for k in ("explicit_nonship", "unmatched", "unavoidable_repeats"))
        adjustable = {}
        for mode in ("all_counted_ignoring_repeats", "known_nonship_only"):
            pool = np.concatenate([row["base"][immutable & (row["known"] | (
                row["unmatched"] if mode == "all_counted_ignoring_repeats" else False)), 0]
                for row, immutable in choices])
            lowest = threshold_floor(pool, EXTRA_BUDGET)
            best_match = 0
            for row, _ in choices:
                calls = row["base"]
                allow = np.ones(len(calls), bool) if lowest is None else calls[:, 0] > lowest
                best_match += int(capacity(row["graph"], calls, allow))
            adjustable[mode] = dict(threshold_strictly_above=lowest, possible_match_upper=best_match)
        report[name] = dict(at_inherited_cut=at_cut, fixed_by_day=by_day, allowed_new_threshold=adjustable)
    return report


def audit(project, data, output):
    def followup(r, cfar, early, late, cut, _support, _inherited, destination):
        guard = runpy.run_path(str(PUBLIC / "west_short_vh_guard_iq_prediction/guard_iq.py"))
        read_capacity = guard["BASE"].capacity
        data_by_day = {}
        states = {}
        for day, view in late().items():
            data_by_day[day], states[day] = read_day(r, project, data, day, view, cut, guard)
        historical = {role: sum(x["original_roles"][role] for x in data_by_day.values()) for role in ROLES}
        if historical != dict(tp=136, explicit_nonship=207, unmatched=330, duplicate=1, ignored=21):
            raise ValueError("The existing 136-vessel, 538-extra operating point did not reproduce.")
        outcomes = limits(states, next(iter(states.values()))["masks"], cut, read_capacity)
        if outcomes["current_double_gate"]["at_inherited_cut"]["explicit_nonship"] != 47:
            raise ValueError("The existing 47 explicit nonships without an actionable reading did not reproduce.")
        r.engine.save(destination / "results.json", dict(
            installed_protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            historical_baseline_roles=historical, inherited_final_cut=cut, raw_gate=r.CUT, late=data_by_day,
            windows=outcomes, budget=EXTRA_BUDGET, reference_ships=r.engine.SCOPES["full"][1],
            area_km2=r.engine.SCOPES["full"][0], formal_confirmation_scored=False,
            used_late_truth_for_feasibility_only=True, trained_model=False))
    neighbors.run(project, data, output, calibrate_followup=followup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    file = HERE / "results.json"
    if file.exists() and not opts.verify:
        raise FileExistsError("Existing support audit")
    with TemporaryDirectory(prefix="west_vh_boundary_", dir=opts.data) as scratch:
        folder = Path(scratch)
        audit(opts.project, opts.data, folder)
        output = folder / file.name
        if opts.verify:
            body = output.read_bytes()
            if body != file.read_bytes():
                raise ValueError("Independent support audit differs.")
            receipt = {"byte_exact": {file.name: sha256(body).hexdigest()}, "formal_confirmation_scored": False}
            (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8", newline="\n")
        else:
            output.replace(file)


if __name__ == "__main__":
    main()
