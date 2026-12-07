"""Count optional work and exact minimum decision edits for bounded West scores."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "west_rd_observed_support_frontier"
DAYS = ("20200824", "20200910")
WIDTHS = (0.75, 1.0)
TARGET = 132
CAP = 3


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def first_false(values, predicate):
    lo, hi = 0, len(values)
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(values[mid]):
            lo = mid + 1
        else:
            hi = mid
    return lo


def edits(target, cap, base_rank, base_charge):
    return max(0, target - base_rank), max(0, base_charge - cap)


def workload(model, tile, day, fixed_cut, width, registered):
    score = model.score
    lower = score - width * model.active
    upper = score + width * model.active
    si = model.ship_idx
    base_floor = model.free_threshold(width, width, TARGET, CAP)
    if base_floor != registered["chosen_threshold"]:
        raise ValueError("Prior chosen-threshold result changed")

    def detail(cut, counts=False):
        must = lower >= cut
        may = upper >= cut
        optional = may & ~must
        base = score >= cut
        forced = model.forced_charges(must)[0]
        rank = model.rank(may[si])
        base_rank = model.rank(base[si])
        base_extras = int((base & model.cost).sum() + (base & si).sum() - base_rank)
        feasible = forced <= CAP and rank >= TARGET
        promote, drop = edits(TARGET, CAP, base_rank, base_extras)
        record = dict(threshold=float(cut), always_accepted=int(must.sum()),
                      optional_rows=int(optional.sum()), always_rejected=int((~may).sum()),
                      optional_old_pass=int((optional & base).sum()),
                      optional_old_reject=int((optional & ~base).sum()), feasible=feasible,
                      maximum_matches=rank, forced_charge=forced, old_matches=base_rank,
                      old_charge=base_extras, minimum_promotions=promote if feasible else None,
                      minimum_suppressions=drop if feasible else None)
        if counts:
            record["optional_by_day"] = {
                key: dict(rows=int((optional & (day == i)).sum()),
                          distinct_projection_blocks=int(len(np.unique(tile[optional & (day == i)]))))
                for i, key in enumerate(DAYS)
            }
            record["optional_by_role"] = {
                key: int((optional & (model.role == key)).sum()) for key in sorted(set(model.role))
            }
        return record

    fixed = detail(fixed_cut, True)
    registered_fixed = registered["fixed"]
    if (fixed["maximum_matches"], fixed["forced_charge"]) != (
            registered_fixed["maximum_matches"], registered_fixed["forced_extra"]):
        raise ValueError("Prior operating result changed")
    if not base_floor["feasible"]:
        return dict(original_locked_cut=fixed, lowest_charge_feasible_cut=detail(base_floor["threshold"], True),
                    eligible_score_states=0)
    floor = base_floor["threshold"]
    # Every predicate uses >=. A new state begins one representable step above an event.
    events = np.unique(np.r_[lower, score, upper])
    cuts = np.r_[floor, np.nextafter(events[events >= floor], np.inf)]
    stop = first_false(cuts, lambda cut: model.rank(upper[si] >= cut) >= TARGET)
    active_cuts = cuts[:stop]
    candidates = [detail(cut) for cut in active_cuts]
    if not candidates or not all(point["feasible"] for point in candidates):
        raise ValueError("Feasible score interval has changed")
    if stop < len(cuts):
        assert model.rank(upper[si] >= cuts[stop]) < TARGET

    def edit_count(point):
        return point["minimum_promotions"] + point["minimum_suppressions"]

    smallest_work = min(candidates, key=lambda x: (x["optional_rows"], edit_count(x), x["threshold"]))
    smallest_edit = min(candidates, key=lambda x: (edit_count(x), x["optional_rows"], x["threshold"]))
    return dict(original_locked_cut=fixed, eligible_score_states=len(active_cuts),
                first_feasible=detail(active_cuts[0], True), last_feasible_state=detail(active_cuts[-1], True),
                smallest_optional_query=detail(smallest_work["threshold"], True),
                smallest_decision_edit=detail(smallest_edit["threshold"], True))


def check_edits():
    """Exhaustive toy matching check of charges and simultaneous edit minima."""
    def subsets(values):
        return [set(xs) for size in range(len(values) + 1) for xs in combinations(values, size)]

    def rank(group, edges):
        def walk(left, used):
            if not left:
                return len(used)
            i, *rest = left
            choices = [walk(rest, used)]
            choices.extend(walk(rest, used | {r}) for r in edges.get(i, ()) if r not in used)
            return max(choices)

        return walk(sorted(group), set())

    cohorts = (
        ({0: {0, 1}, 1: {0}, 2: {0}, 3: {1}}, {4}),
        ({0: {0, 1}, 1: {1, 2}, 2: {0}, 3: {1}}, {4, 5}),
        ({0: {0}, 1: {0}, 2: {0}, 3: {0}}, {4}),
    )
    count = 0
    for edges, costs in cohorts:
        options = subsets(tuple(range(6)))
        stats = [(group, rank(group, edges)) for group in options]
        states = [(group, rr, len(group & costs) + len(group & edges.keys()) - rr) for group, rr in stats]
        for must, _, fixed_charge in states:
            for may, potential, _ in states:
                if not must <= may:
                    continue
                inside = [(j, r, k) for j, r, k in states if must <= j <= may]
                for baseline, b_r, b_c in inside:
                    for cap in range(fixed_charge, 4):
                        for target in range(potential + 1):
                            choices = [(len(j - baseline), len(baseline - j))
                                       for j, jr, jc in inside if jr >= target and jc <= cap]
                            add, drop = edits(target, cap, b_r, b_c)
                            assert (add, drop) in choices
                            assert all(a >= add and d >= drop for a, d in choices)
                            count += 1
    return count


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / folder) for folder in
                    ("tools_local", "power_rd_projection", "local_rd_input", "")]
    source = SimpleNamespace(**runpy.run_path(str(PRIOR / "study.py")))
    load = source.load
    edit = load("west_residual_edit_budget/study.py")
    core = load("west_original_halfwindow_rerank/study.py")
    half = core.load_script("west_july_half_window_confirmation/study.py", "workload_short")
    surface = load("west_ground_background_surface/study.py")
    r = load("rd_native_spectral_filter/rd_filter.py")
    cfar = load("west_joshi_rd_cfar_baseline/cfar.py")
    anchor = read(PUBLIC / "west_annotation_priority" / "lock.json")
    prior = read(PRIOR / "results.json")["scopes"]["late"]
    frames, tiles, days = [], [], []
    for i, day in enumerate(DAYS):
        calls = r.engine.original(data, day, "full")
        actual = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
        if actual != anchor["candidate_sha256"][f"{day}/full"]:
            raise ValueError(f"Original development candidate list changed for {day}.")
        short = half.reader.support_only(r, project, data, day, calls[:, 1:], pulses=64, columns=17)
        values, _ = surface.extract(r, data, day, calls, "full")
        ground = np.isfinite(values).all(axis=1)
        assert (int(short.sum()), int(ground.sum())) == source.EXPECTED[day]
        _, edges, roles = edit.scene_data(cfar, r, data, project, day, "full", calls)
        frames.append((calls, edges, roles, short, ground))
        tiles.append(np.unique(calls[:, 1:].astype(int) // 512, axis=0, return_inverse=True)[1])
        days.append(np.full(len(calls), i, dtype=int))
        print(day, len(calls), int(short.sum()), int(ground.sum()), flush=True)
    score, graph, roles, support = edit.merge(frames)
    assert graph.shape == (prior["covered_candidates"], prior["reference_ships"])
    tile = np.concatenate(tiles)
    day = np.concatenate(days)
    masks = source.partition(support["short_vh"], support["classic_high"])
    result = {}
    for name in ("short", "ground", "union"):
        model = edit.Chamber(score, graph, roles, masks[name], anchor["high_score_threshold"])
        result[name] = {str(width): workload(model, tile, day, model.high_cut, width,
                                             prior["scope_rules"][name]["at_amplitudes"][str(width)])
                        for width in WIDTHS}
        print(name, {w: point["eligible_score_states"] for w, point in result[name].items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = check_edits()
    print("Exhaustive synthetic states:", cases, flush=True)
    receipt = dict(scope="two historical development acquisitions", matched_target=TARGET,
                   charge_budget=CAP, synthetic_exact_checks=cases,
                   protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                   prior_receipt_sha256=digest(PRIOR / "results.json"),
                   downloaded_bytes=0, formal_scored_area_km2=0,
                   cases=run(args.project, args.data))
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
