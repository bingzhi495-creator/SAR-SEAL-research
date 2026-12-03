"""Audit engineering limits from ordinary published score-prefix counts."""
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "west_cfar_phase_confirmation"
PRIMARY = ("original", "os", "joshi_k", "joshi_k_phase256", "joshi_k_reverse256",
           "joshi_k_incoherent256", "joshi_k_excess256")
FUSION = ("classical_fusion", "classical_phase256", "classical_reverse256")
UNCERTAIN = ("unmatched", "ignored", "duplicate")
ALL_ROLES = ("tp", "explicit_nonship", *UNCERTAIN)


def read(name):
    return json.loads((SOURCE / name).read_bytes())


def verify_receipt(file, verification, key):
    verified = read(verification)
    actual = sha256((SOURCE / file).read_bytes()).hexdigest()
    assert actual == verified[key][file], file
    assert verified["formal_confirmation_scored"] is False
    return actual


def roles(point):
    count = {name: point["breakdown"].get(name, 0) for name in ALL_ROLES}
    assert count["tp"] == point["tp"]
    assert sum(count[k] for k in ("explicit_nonship", "unmatched", "duplicate")) == point["fp"]
    if "days" in point:
        assert all(sum(day.get(k, 0) for day in point["days"].values()) == v
                   for k, v in count.items())
    return count


def strict_known_budget_upper(knots, ship_targets, budget, n):
    violating = [(point, ship_targets[label]) for label, point in knots.items()
                 if point is not None and roles(point)["explicit_nonship"] > budget]
    if not violating:
        raise ValueError("No published prefix exceeds the confirmed nonship budget")
    point, required = max(violating, key=lambda x: x[0]["threshold"])
    count = roles(point)
    assert count["tp"] >= required > 0
    # Every feasible threshold is strictly above this first attainment of required.
    # A stricter threshold excludes the complete tied score group.
    maximum_known = required - 1
    # Intentionally give every uncertain or repeated record its own additional true ship.
    possible_new = sum(count[k] for k in UNCERTAIN)
    return dict(witness_first_attainment=required, witness_threshold=point["threshold"],
                closed_prefix_roles=count, reference_known_tp_upper=maximum_known,
                all_role_optimistic_extra_ship_credit=possible_new,
                optimistic_recall_upper=(maximum_known + possible_new) / (n + possible_new))


def summarize_locked(point, area):
    k = roles(point)
    all_credit = k["tp"] + sum(k[u] for u in UNCERTAIN)
    return dict(roles=k, reference_extra=point["fp"],
                confirmed_nonship_per_1000_km2=k["explicit_nonship"] * 1000 / area,
                optimistic_precision_upper_with_uncertain_credit=all_credit / (all_credit+k["explicit_nonship"]))


def audit():
    sources = {
        "results.json": verify_receipt("results.json", "verification.json", "hashes"),
        "classical_results.json": verify_receipt("classical_results.json", "classical_verification.json", "exact"),
    }
    result = read("results.json")
    combined = read("classical_results.json")
    assert all(x["formal_confirmation_scored"] is False for x in (result, combined))
    scopes = {}
    for key, s in result["scopes"].items():
        same_support = combined["scopes"][key]
        n, area = s["reference_ships"], s["area_km2"]
        budget = int(area // 1000)
        assert s["shared_counts"] == same_support["measured_support"]
        assert s["shared_available_matches"] == same_support["common_observable_ships"]
        same_hits = {row["early_selected"]["pool_matches"] for row in s["results"].values()}
        assert same_hits == {s["shared_available_matches"]}
        needed = (4 * n + 4) // 5
        tests = {}
        for name in PRIMARY:
            row = s["results"][name]
            selection = row["early_selected"]
            strict = selection["hindsight_area"]
            assert strict is None or strict["fp"] <= budget
            tests[name] = dict(pooled_ranked_support_matches=selection["pool_matches"],
                               exact_ordinary_extra_budget_best_hits=0 if strict is None else strict["tp"],
                               exact_ordinary_extra_budget_best_role_tally=None if strict is None else roles(strict),
                               known_only_budget_bound=strict_known_budget_upper(selection["froc"],
                                                                                s["froc_hindsight_ship_targets"], budget, n),
                               common_july_lock=summarize_locked(selection["ordinary_july_locked"], area),
                               whole_july_lock=summarize_locked(row["whole_scope_july_veto"], area))
        for name in FUSION:
            selection = same_support["comparisons"][name]
            targets = {k: ceil(float(k) * same_support["common_observable_ships"])
                       for k in selection["matched_counts"]}
            tests[name] = dict(known_only_budget_bound=strict_known_budget_upper(selection["matched_counts"],
                                                                                 targets, budget, n),
                               common_july_lock=summarize_locked(selection["locked"], area))
        assert all(x["known_only_budget_bound"]["reference_known_tp_upper"] < needed for x in tests.values())
        assert all(x["known_only_budget_bound"]["optimistic_recall_upper"] < .8 for x in tests.values())
        same100 = {}
        if key == "full":
            for name in ("joshi_k", "joshi_k_phase256"):
                point = s["results"][name]["early_selected"]["froc"]["original_early_lock_hit_count"]
                assert point["tp"] == 100
                same100[name] = roles(point)
        scopes[key] = dict(reference_ships=n, area_km2=area, min_registered_hits=needed,
                           max_ordinary_extra=budget, common_measurable_candidates=s["shared_counts"],
                           observed_all_prefix_reference_matches=s["shared_available_matches"],
                           unmatched_support_gap_to_target=needed-s["shared_available_matches"],
                           methods=tests, matched100_roles=same100)
    return dict(scopes=scopes, source_result_sha256=sources, false_alarm_definition="reference_evaluation",
                only_ordinary_source_aggregates_read=True, formal_confirmation_scored=False)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))


