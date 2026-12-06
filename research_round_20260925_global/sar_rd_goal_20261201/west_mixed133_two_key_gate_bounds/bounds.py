"""Sharp two-gate overlap bounds from published, per-role historical margins."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
CHARGED = ("explicit_nonship", "unmatched", "duplicate")
HISTORIC = "west_residual_facility_two_keys_recovery"
COHERENCE = "west_coherence_support_release"
MIXED = "west_mixed133_overlap_counterfactual/receipt.json"


def read(root, path):
    body = (root / path).read_bytes()
    return json.loads(body), sha256(body).hexdigest()


def interval(properties, field):
    return [min(properties[field]), max(properties[field])]


def sum_bounds(values):
    return [sum(x[0] for x in values), sum(x[1] for x in values)]


def evaluate(original, supported, truth, reflected, current, coh):
    """Enumerate partitions of original rows into disjoint current/coherence states."""
    if not 0 <= min(truth, reflected) <= max(truth, reflected) <= supported <= original:
        raise ValueError("Historical gate falls outside measured union")
    feasible = {}
    for total_current in range(current[0], current[1] + 1):
        for total_coh in range(coh[0], coh[1] + 1):
            if not 0 <= total_coh <= total_current <= original:
                continue
            capacity = (total_coh, total_current - total_coh, original - total_current)

            def placements(marked):
                return [(a, b, marked - a - b)
                        for a in range(min(capacity[0], marked) + 1)
                        for b in range(min(capacity[1], marked - a) + 1)
                        if 0 <= marked - a - b <= capacity[2]]

            for real, mirror in product(placements(truth), placements(reflected)):
                # Both gates share a measured set. Their overlap can always be
                # arranged to maximize intersection inside each state.
                if sum(max(x, y) for x, y in zip(real, mirror, strict=True)) > supported:
                    continue
                metrics = {
                    "real_both_keys": real[0], "mirror_both_keys": mirror[0],
                    "real_minus_mirror_both_keys": real[0] - mirror[0],
                    "real_history_only_current": sum(real[:2]),
                    "mirror_history_only_current": sum(mirror[:2]),
                    "real_history_extra_outside_local_coherence": real[1],
                    "mirror_history_extra_outside_local_coherence": mirror[1],
                    "real_or_local_union": total_coh + real[1],
                    "mirror_or_local_union": total_coh + mirror[1],
                }
                for key, value in metrics.items():
                    feasible.setdefault(key, set()).add(value)
    if not feasible:
        raise ValueError("No joint row table satisfies certified source margins")
    return {key: interval(feasible, key) for key in feasible}


def phase(root, files, mixed, phase_name, name):
    release, release_digest = read(root, COHERENCE + "/" + name)
    historic, historic_digest = read(root, HISTORIC + "/" + name)
    files[COHERENCE + "/" + name] = release_digest
    files[HISTORIC + "/" + name] = historic_digest
    if release["chosen"] != "released_true" or historic["chosen"] != "history":
        raise ValueError("Unexpected inherited historical operating point")
    if phase_name == "calibration":
        if release["points"]["released_true"]["tp"] != 71 or release["points"]["released_true"]["fp"] != 186:
            raise ValueError("Current July fixed evidence changed")
    elif (release["points"]["released_true"]["tp"], release["points"]["released_true"]["fp"]) != (133, 207):
        raise ValueError("Current late-day fixed evidence changed")

    day_result = {}
    for day, entries in historic["by_day"].items():
        day_result[day] = {}
        scoped = mixed["additional_local_rejections_on_surviving_rows_by_day_and_location"][phase_name][day]["site50"]
        for role in ROLES:
            n = entries["near"][role]
            if phase_name == "later_historical":
                current = mixed["remaining_typed_role_counts_by_day"][day][role]["site50"]
            else:
                # July history flags are zero anyway. Do not infer exact post-release
                # row identities from one fixed-threshold tally.
                current = [0, n]
            if phase_name == "calibration" and (entries["true_gate"][role] or entries["control_gate"][role]):
                raise ValueError("July no-effect verification needs reviewing")
            day_result[day][role] = evaluate(n, entries["supported"][role], entries["true_gate"][role],
                                             entries["control_gate"][role], current, scoped[role])
    features = list(next(iter(next(iter(day_result.values())).values())))
    pooled = {metric: {role: sum_bounds([roles[role][metric] for roles in day_result.values()])
                       for role in ROLES} for metric in features}
    budget = {}
    base = release["points"]["released_true"]
    for metric, removals in pooled.items():
        if "minus_mirror" in metric:
            continue
        low, high = sum_bounds([removals[role] for role in CHARGED])
        vessel_loss = removals["tp"]
        budget[metric] = {"charged_rows_removed_role_preserving_bound": [low, high],
                          "charged_after_role_preserving_bound": [base["fp"] - high, base["fp"] - low],
                          "previously_matched_rows_removed_bound": vessel_loss,
                          "true_ship_count_after_without_association_changes_bound":
                              [base["tp"] - vessel_loss[1], base["tp"] - vessel_loss[0]]}
    return {"dated_role_bounds": day_result, "pooled_role_bounds": pooled, "conditional_points": budget}


def self_test():
    # Tiny direct row-level enumeration independently verifies an ambiguous
    # case, including the common-support restriction for both history gates.
    from itertools import combinations

    world = set(range(5))
    hypotheses = []
    for cur, rea, rot in product(combinations(world, 4), combinations(world, 3), combinations(world, 2)):
        real, mir, cur = set(rea), set(rot), set(cur)
        if len(real | mir) > 3:
            continue
        for option in combinations(cur, 2):
            local = set(option)
            hypotheses.append((len(local & real), len(local & mir), len(local & real) - len(local & mir),
                               len((real & cur) - local), len((mir & cur) - local)))
    table = evaluate(5, 3, 3, 2, [4, 4], [2, 2])
    for name, vals in zip(("real_both_keys", "mirror_both_keys", "real_minus_mirror_both_keys",
                           "real_history_extra_outside_local_coherence",
                           "mirror_history_extra_outside_local_coherence"), zip(*hypotheses), strict=True):
        if table[name] != [min(vals), max(vals)]:
            raise ValueError("Joint table bounds disagree with exhaustive row control")
    return len(hypotheses)


def run(root):
    mixed, digest = read(root, MIXED)
    proofs = {MIXED: digest}
    for proof in mixed["ordinary_receipts"]:
        name = proof["ordinary_public_path"]
        _, seen = read(root, name)
        if seen != proof["sha256"]:
            raise ValueError("The existing anonymous overlap source receipt changed")
    early = phase(root, proofs, mixed, "calibration", "lock.json")
    late = phase(root, proofs, mixed, "later_historical", "results.json")
    true = late["pooled_role_bounds"]["real_both_keys"]
    control = late["pooled_role_bounds"]["mirror_both_keys"]
    separation = late["pooled_role_bounds"]["real_minus_mirror_both_keys"]["explicit_nonship"]
    if true["explicit_nonship"] != [5, 8] or control["explicit_nonship"] != [0, 3] or separation[0] != 2:
        raise ValueError("Source-specific two-key counts did not reproduce the analytical prediction")
    if any(early["conditional_points"][name]["charged_rows_removed_role_preserving_bound"] != [0, 0]
           for name in ("real_both_keys", "mirror_both_keys")):
        raise ValueError("One conjunction would enable in July and needs prospective replay")
    return {"aggregate_inference_only": True, "actual_new_detector_replay": False,
            "formal_scoring": False, "training_inputs_read": 0,
            "enumerated_tiny_independent_controls": self_test(),
            "july_admission": {"reference_ships_kept": 71, "charged": 186, "two_key_delta": 0,
                               "eligible": False, "selected": "unchanged_current_workpoint"},
            "historical_operating_point_locked": {"tp": 133, "reference_ships": 165, "charged": 207,
                                                   "area_km2": mixed["area_km2"]},
            "ordinary_receipts": proofs, "early_bounds": early, "late_bounds": late}


if __name__ == "__main__":
    arguments = ArgumentParser(description=__doc__)
    arguments.add_argument("public_continuation", type=Path)
    args = arguments.parse_args()
    print(json.dumps(run(args.public_continuation), indent=2, sort_keys=True, allow_nan=False))
