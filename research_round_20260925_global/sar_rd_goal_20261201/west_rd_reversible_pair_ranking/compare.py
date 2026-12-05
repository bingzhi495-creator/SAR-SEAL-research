"""Check paired training inputs and extract comparable anonymous West scores."""

import json
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODES = ("all_pairs", "reversible_pairs")
WORKPOINTS = ("inherited_high", "inherited_strict", "july_high", "july_strict",
              "july_joint", "late_same132", "late_area_precision90")


def artifact(mode, stem):
    return json.loads((HERE / f"{mode}_{stem}.json").read_bytes())


def abbreviated(point):
    return None if point is None else {key: point[key] for key in ("tp", "fp")}


def verify():
    lock_a, lock_b = (artifact(arm, "lock") for arm in MODES)
    result_a, result_b = (artifact(arm, "results") for arm in MODES)
    budget_a, budget_b = lock_a["training"], lock_b["training"]
    for key in ("fit_ships", "fit_explicit_nonship", "requested_rounds", "equivalent_exposures",
                "updates", "batch_size", "sample_slots", "exposure", "parameters",
                "initial_parameters_sha256", "initial_lr", "final_lr", "composition"):
        if budget_a[key] != budget_b[key]:
            raise ValueError(f"Expected paired exposure and initialization. Changed training field: {key}")
    for key in ("early_coverage", "early_reference_ships", "early_area_km2", "baseline_high",
                "baseline_strict", "protocols_sha256"):
        if lock_a[key] != lock_b[key]:
            raise ValueError(f"Changed calibrated data field: {key}")
    if (lock_a["calibration"]["baseline"] != lock_b["calibration"]["baseline"]
            or result_a["report"]["baseline"] != result_b["report"]["baseline"]):
        raise ValueError("Inherited decisions must be reproduced identically")
    for key in ("coverage", "actual_area_km2", "reference_ships", "whole_candidate_count", "match_radius_m"):
        if result_a[key] != result_b[key]:
            raise ValueError(f"Changed common scope: {key}")
    hashes = {}
    for mode, lock, results in zip(MODES, (lock_a, lock_b), (result_a, result_b), strict=True):
        for kind in ("lock", "results"):
            filename = f"{mode}_{kind}.json"
            hashes[filename] = sha256((HERE / filename).read_bytes()).hexdigest()
        if results["lock_sha256"] != hashes[f"{mode}_lock.json"] or lock["late_reference_read_before_lock"]:
            raise ValueError("Result is not linked to the calibration that predates replay")
        if lock["formal_confirmation_scored"] or results["formal_confirmation_scored"]:
            raise ValueError("Unexpected use of independent engineering confirmation")
    counters = (budget_a["pair_accounting"], budget_b["pair_accounting"])
    for key in ("batches", "all_pair_slots", "reversible_pair_slots", "batches_without_reversible_pairs"):
        if counters[0][key] != counters[1][key]:
            raise ValueError(f"Changed inherited batch membership: {key}")
    if (counters[0]["chosen_pair_slots"] != counters[0]["all_pair_slots"]
            or counters[1]["chosen_pair_slots"] != counters[1]["reversible_pair_slots"]):
        raise ValueError("Training entered unexpected ordered pairs")

    rows = {"baseline": result_a["report"]["baseline"]["ensemble"]}
    for arm, results in zip(MODES, (result_a, result_b), strict=True):
        for name in ("union_physical", "physical_quarter"):
            rows[f"{arm}/{name}"] = results["report"][name]["ensemble"]
    table = {name: {key: abbreviated(point.get(key)) for key in WORKPOINTS}
             for name, point in rows.items()}
    combined = dict(verified_sha256=hashes, updates_per_seed=budget_a["updates"],
                    paired_seeds=budget_a["seed_order"], match_radius_m=result_a["match_radius_m"],
                    retrospective_scope_km2=result_a["actual_area_km2"],
                    training_pairs={mode: records for mode, records in zip(MODES, counters, strict=True)},
                    matched_control=True, report=table, formal_confirmation_scored=False)
    (HERE / "comparison.json").write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    verify()
