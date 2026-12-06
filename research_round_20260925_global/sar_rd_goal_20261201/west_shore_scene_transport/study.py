"""Audit cross-acquisition transport and measured range-mode contribution."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WITNESS = ROOT / "west_shore_operating_witness"
SHORE = ROOT / "west_geographic_multiaxis_budget"
TARGET = 132
BUDGET = 3
MIN_REFERENCE = 16
COUNT_RADIUS_M = 1000.
DENSITY_THRESHOLD = 24
SEED = 28199


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def blocks(keys):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    return {key: np.asarray(ids) for key, ids in groups.items()}


def evaluate_cdf(x, sample):
    unique, counts = np.unique(sample, return_counts=True)
    ranks = (np.cumsum(counts) - .5 * counts) / len(sample)
    out = np.interp(x, unique, ranks)
    left, right = x < unique[0], x > unique[-1]
    for select, j, k in ((left, 0, 1), (right, -1, -2)):
        # Linear end slopes preserve even rows outside a comparison scene's range.
        slope = (ranks[j] - ranks[k]) / (unique[j] - unique[k])
        out[select] = ranks[j] + (x[select] - unique[j]) * slope
    return out


def align_scores(scores, date, keys, *, other):
    date = np.asarray(date)
    order = np.unique(date)
    if len(order) != 2:
        raise ValueError("Scene exchange expects exactly two acquisition dates")
    result = scores.copy()
    profiles = Counter()
    for ids in blocks(keys).values():
        before = scores[ids]
        if not (np.isfinite(before) == np.isfinite(before[0])).all():
            raise ValueError("A fixed block must have one shared measured-axis mask")
        members = [ids[date[ids] == current] for current in order]
        if min(map(len, members)) < MIN_REFERENCE:
            profiles["blocks_below_minimum_population"] += 1
            continue
        profiles["supported_blocks"] += 1
        for j in np.flatnonzero(np.isfinite(before[0])):
            distributions = [scores[ix, j] for ix in members]
            if any(np.min(d) == np.max(d) for d in distributions):
                profiles["constant_axis_blocks"] += 1
                continue
            for d, ix in enumerate(members):
                new = evaluate_cdf(distributions[d], distributions[1 - d if other else d])
                order_check = np.argsort(distributions[d], kind="stable")
                if not np.array_equal(np.sign(np.diff(new[order_check])),
                                      np.sign(np.diff(distributions[d][order_check]))):
                    raise ValueError("An order-preserving score mapping lost a measured strict order")
                result[ix, j] = new
            profiles["transformed_axis_blocks"] += 1
            profiles["transformed_row_axes"] += len(ids)
    if not np.array_equal(np.isfinite(result), np.isfinite(scores)):
        raise ValueError("Transport changed physical availability")
    return result, dict(profiles)


def date_departure(keys, date, available):
    return [key + ((d if v else "shared"),) for key, d, v in zip(keys, date, available, strict=True)]


def extra_stratum(keys, code):
    return [key + (bool(c),) for key, c in zip(keys, code, strict=True)]


def local_density(date, points):
    count = np.empty(len(points), dtype=int)
    for ids in blocks(date).values():
        positions = points[ids]
        count[ids] = np.asarray(cKDTree(positions).query_ball_point(
            positions, COUNT_RADIUS_M, return_length=True), dtype=int) - 1
    return count


def exchange_density(dense, keys):
    raw = dense.copy()
    random = np.random.default_rng(SEED)
    for key, ids in sorted(blocks(keys).items()):
        raw[ids] = random.permutation(dense[ids])
        if raw[ids].sum() != dense[ids].sum():
            raise ValueError(f"Changed amount of eligible density in {key}")
    changed = int(np.count_nonzero(raw != dense))
    if changed == 0:
        raise ValueError("Density control did not change any assignments")
    return raw, changed


def prefs_fixed(pair, scenes, positives):
    offsets = {}
    last = 0
    for day, scene in scenes.items():
        offsets[day] = last
        last += len(scene.events)
    rank = np.argsort(-pair["table"][positives, 0], kind="stable").tolist()
    preferences = []
    for i in positives:
        day = pair["days"][i]
        scene = scenes[day]
        member = scene.order[tuple(pair["positions"][i])]
        row, _ = scene.neighbors[member]
        preferences.append([int(j) + offsets[day] for j in row])
    return rank, preferences


def run(project, data, scratch):
    with patch.object(sys, "path", [str(WITNESS), *sys.path]):
        witness = load("transport_witness_input", WITNESS / "study.py")
    source = load("transport_shore_input", SHORE / "study.py")
    reference = witness.load("transport_solver", WITNESS / "solver.py") if hasattr(witness, "load") else load("transport_solver", WITNESS / "solver.py")
    patch_load = source.load
    arms = []

    def collect(name, path):
        module = patch_load(name, path)
        if name == "recorded_mode_west":
            capture = module.capture_mode

            def take(*args):
                result = capture(*args)
                arms.extend(result[2])
                return result

            module.capture_mode = take
        return module

    with patch.object(source, "load", collect):
        captured, scenes = witness.load_capture(source, project, data, scratch)
    verified, core, pair, full, axes, high, _, coasts, support = captured
    if len(full) != 30606 or len(axes) != 20:
        raise ValueError("Historical capacity data disagree with the existing lock")
    coastal = coasts["gshhg_three_classes"]
    date = pair["days"]
    raw_high = pair["table"][:, 0] >= high
    roles = pair["roles"]
    positives = np.flatnonzero(roles == "ship_neighbor")
    graph = pair["graph"][positives]
    original_scores = full[:, axes]
    base = [tuple(q) + (bool(h), int(c))
            for q, h, c in zip(np.isfinite(original_scores), raw_high, coastal, strict=True)]
    observed_mode = np.isfinite(original_scores[:, -2])
    real, real_size = align_scores(original_scores, date, base, other=False)
    swap, swap_size = align_scores(original_scores, date, base, other=True)
    all_date = date_departure(base, date, np.ones(len(base), dtype=bool))
    points = witness.map_positions(pair, scenes)
    count = local_density(date, points)
    dense = count >= DENSITY_THRESHOLD
    shuffled, changed = exchange_density(dense, all_date)
    specs = {
        "common": (original_scores, base),
        "full_date": (original_scores, all_date),
        "date_high_only": (original_scores, date_departure(base, date, raw_high)),
        "date_low_only": (original_scores, date_departure(base, date, ~raw_high)),
        "date_offshore_only": (original_scores, date_departure(base, date, coastal == 0)),
        "date_actual_mode_only": (original_scores, date_departure(base, date, observed_mode)),
        "common_self_cdf": (real, base),
        "common_other_cdf": (swap, base),
        "common_local_density": (original_scores, extra_stratum(base, dense)),
        "common_local_density_permuted": (original_scores, extra_stratum(base, shuffled)),
    }
    first_short_mode = pair["table"].shape[1] + 2
    if list(arms) != ["common_hann", "second_half_phase_control", "matched_score_swap", "actual_range_mode"]:
        raise ValueError(f"Range-mode controls were not restored: {arms}")
    if tuple(axes[-2:]) != (first_short_mode + 6, first_short_mode + 7):
        raise ValueError("Real measured residual and sum must be the last two axes")
    for candidate in ("common_hann", "second_half_phase_control", "matched_score_swap"):
        begin = first_short_mode + 2 * arms.index(candidate)
        values = np.column_stack((original_scores[:, :-2], full[:, begin:begin+2]))
        if not np.array_equal(np.isfinite(values), np.isfinite(original_scores)):
            raise ValueError("Source placebo changes which physical support is available")
        specs[f"common_{candidate}"] = (values, base)
        specs[f"dated_{candidate}"] = (values, all_date)
    expected = source.read(WITNESS / "results.json")
    preferences = prefs_fixed(pair, scenes, positives)
    out = {}
    for name, (scores, memberships) in specs.items():
        forced = core.forced_sets(scores, roles, memberships, positives, witness.CHARGE)
        relaxed = core.shared_curve(forced,graph,BUDGET)["matched_by_shared_budget"]
        closure = reference.positive_closure(scores,memberships,positives)
        bound = 0
        for target in range(relaxed[-1], 0, -1):
            check = reference.solve(closure,forced,graph,target=target,limit=BUDGET)
            if "matched" in check:
                bound = int(check["matched"])
                break
            if not check["certified_infeasible"]:
                raise ValueError(f"No capacity certificate for {name} {target}: {check}")
        fixed = reference.solve(closure,forced,graph,target=TARGET,limit=32,ordered_preferences=preferences)
        out[name] = dict(geometry_max_with_duplicates_at3=bound, without_duplication_accounting_0_to_3=relaxed,
                         original_order_minimum_for132=fixed, strata=len(set(memberships)),
                         positive_rows_needing_charged_calls=sum(bool(v) for v in forced),
                         distinct_charge_rows_in_any_requirement=len(set.union(set(), *forced)))
        if name in ("common", "full_date"):
            base_name = "original_without_date" if name == "common" else "original_with_date"
            baseline = expected["results"][base_name]
            if bound != baseline["duplicate_charged_maximum_by_budget"][-1] or (
                fixed["certified_minimum"] != baseline["minimum_with_fixed_score_matching"]["certified_minimum"]
            ):
                raise ValueError(f"Old verified geometry/greedy evidence changed: {name}")
        print(name, out[name], flush=True)

    return dict(protocol_sha256=stamp(HERE / "PROTOCOL_ZH.md"), inherited_witness_sha256=stamp(WITNESS / "results.json"),
                candidate_count=len(full), reference_count=165, area_km2=3207.8956, shared_budget=BUDGET, target=TARGET,
                geometry_scope_historical=True, official_confirmation_scored=False,
                mode_available_by_date=support, mode_arm_names=arms,
                unsupervised_alignment={"self":real_size, "other":swap_size},
                local_density=dict(radius_m=COUNT_RADIUS_M, threshold_neighbors=DENSITY_THRESHOLD,
                                   count_by_day={day:int(dense[date==day].sum()) for day in np.unique(date)},
                                   placebo_assignments_changed=changed),
                experiments=out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = HERE / "results.json"
    if args.verify != path.exists():
        raise ValueError("Use --verify for subsequent independent evaluation")
    with TemporaryDirectory(prefix="west_shore_transport_", dir=args.data) as work:
        facts = run(args.project, args.data, Path(work))
    body = (json.dumps(facts, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8")
    if args.verify:
        if body != path.read_bytes():
            raise ValueError("Replay changed anonymous results")
        note = dict(anonymous_byte_exact=True, results_sha256=sha256(body).hexdigest(),
                    formal_confirmation_scored=False)
        (HERE / "verification.json").write_bytes((json.dumps(note,indent=2,sort_keys=True)+"\n").encode())
    else:
        with path.open("xb") as out:
            out.write(body)


if __name__ == "__main__":
    main()
