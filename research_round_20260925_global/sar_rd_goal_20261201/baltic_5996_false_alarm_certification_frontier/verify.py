"""Validate the archived scope and cross-check the exact Poisson thresholds."""
import json
import math
from pathlib import Path


def cdf(count, mean):
    return math.exp(-mean) * sum(mean ** value / math.factorial(value) for value in range(count + 1))


def main():
    receipt = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
    assert receipt["conditional_scan_km2"] == 3153.75
    assert receipt["alarm_counts_each_tx_clock_by_group"] == {"25": [0, 0], "31": [6, 6]}
    assert receipt["unresolved_alarm_count"] == 6
    for k, scenario in enumerate(receipt["exposure_required"]):
        assert scenario["maximum_count_k"] == k
        assert scenario["old_alarms_that_must_be_true_for_this_k"] == 6 - k
        assert abs(cdf(k, scenario["necessary_km2"] / 1000) - .05) < 1.e-9
    frontier = receipt["frontier"]
    geometric = frontier["unchanged_plan_asf_and_box_only"]
    assert [row["upper_total_km2"] for row in geometric["optimistic_area_frontier"]] == [
        3153.75, 4695.25, 5346.75, 5978.75
    ]
    assert geometric["minimum_extra_groups_if_no_new_false_alarms_by_k"] == [0, 2] + [None] * 5
    assert frontier["unchanged_plan_box_with_nominal_marine_mask"]["optimistic_area_frontier"][-1][
        "upper_total_km2"] == 5953.0
    assert frontier["all_polish_marine_geometry"]["optimistic_area_frontier"][-1]["upper_total_km2"] == 8716.75
    for name in ("asf_granule_geometry", "marine_regions_eez"):
        assert receipt["sources"][name]["status"] == 200
        assert len(receipt["sources"][name]["sha256"]) == 64
    assert receipt["formal_qualified_area_km2"] == receipt["waveform_bytes_read"] == 0
    assert receipt["whole_area_ship_inventory"] is None
    assert receipt["confirmed_false_alarm_count"] is None
    print("Verified 7 Poisson thresholds, 3 original-box bounds and the zero-score scope.")


if __name__ == "__main__":
    main()