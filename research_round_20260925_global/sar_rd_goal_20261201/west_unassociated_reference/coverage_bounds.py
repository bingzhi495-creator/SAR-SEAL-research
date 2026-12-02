"""Compute fixed-output, favorable adjudication limits from the public replay summary."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

DAYS = ("20200824", "20200910")


def adjudicate_fixed_output(record, reference_ships, area):
    ship, unmatched = record["tp"], record["unmatched"]
    explicit, duplicate = record["explicit_nonship"], record.get("duplicate", 0)
    output_count = ship + unmatched + explicit + duplicate
    budget = math.floor(area / 1000)
    best = ship + unmatched
    conditional_count = output_count - explicit
    compatible_new_missed = (5 * ship - 4 * reference_ships) // 4
    return {
        "tp": ship, "reference_ships": reference_ships, "explicit_nonship": explicit,
        "unmatched": unmatched, "duplicate": duplicate, "ignored": record["ignored"],
        "area_km2": area, "baseline_scored_outputs": output_count,
        "integral_full_area_budget": budget,
        "baseline_reference_precision": ship / output_count,
        "baseline_reference_recall": ship / reference_ships,
        "if_all_unmatched_are_new_distinct_ships_with_original_output": {
            "maximum_reference_precision": best / output_count,
            "remaining_explicit_and_duplicate_alarms": explicit + duplicate,
            "remaining_reference_alarms_per_1000_km2": (explicit + duplicate) * 1000 / area,
        },
        "if_perfect_explicit_nonship_suppression": {
            "full_retained_output_count": conditional_count,
            "necessary_unmatched_resolved_favorably_for_90_percent_reference_precision_given_no_further_suppression": max(
                0, (9 * conditional_count + 9) // 10 - ship),
            "necessary_unmatched_resolved_favorably_for_area_budget": max(0, unmatched + duplicate - budget),
            "remaining_unmatched_and_duplicates_with_no_new_identity": unmatched + duplicate,
        },
        "new_undetected_ships_compared_with_old_reference_set_compatible_with_80_percent_at_current_tp":
            compatible_new_missed if compatible_new_missed >= 0 else None,
    }


def audit(source):
    study = json.loads(source.read_bytes())
    assert not study["formal_confirmation_scored"]
    pooled = study["pooled"]["full"]["compact"]
    aggregate = pooled["arms"]["gate_phase256"]["all_outputs"]
    reference_count = pooled["reference_ships"]
    total_area = pooled["area_km2"]
    dates, rows = {}, Counter()
    for day in DAYS:
        daily = study["daily"][day]["full"]["compact"]
        roles = Counter(daily["fixed_old_first_stage"]["gate_phase256"])
        dates[day] = adjudicate_fixed_output(roles, daily["n_ship"], daily["area_km2"])
        rows.update(roles)
    assert dict(rows) == aggregate
    assert sum(d["reference_ships"] for d in dates.values()) == reference_count
    assert math.isclose(sum(d["area_km2"] for d in dates.values()), total_area)
    result = adjudicate_fixed_output(aggregate, reference_count, total_area)
    assert (result["tp"], result["unmatched"], result["duplicate"]) == (137, 211, 1)
    return {
        "scope": "existing fixed compact native phase256 outputs in two West Africa historical development acquisitions",
        "conditions": (
            "Existing ship/nonship reference roles and duplicate retained. Favorable resolved unmatched means an "
            "independently verified new distinct ship or a suppressed output in the area-budget scenario. "
            "In the precision scenario every favorably resolved unmatched must be a verified new distinct ship. "
            "Do not infer true identities from any counterfactual."
        ),
        "pooled": result,
        "per_acquisition_disclosure": dates,
        "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=here.parent / "echo_native_confirmation" / "results.json")
    parser.add_argument("--output", type=Path, default=here / "coverage_bounds.json")
    args = parser.parse_args()
    report = audit(args.source)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
