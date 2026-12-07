"""Audit the published aggregate against ordinary local inputs without image transfers."""

import argparse
from hashlib import sha256
from pathlib import Path

from study import ANGLES, HERE, PARALLEL_OFFSETS, PUBLIC, RADII, candidate_pool, native_report, read


def verify(project, data):
    result = read(HERE / "results.json")
    _, alarms = candidate_pool(data)
    assert result["ordered_position_sha256"] == sha256(alarms.astype("<f8").tobytes()).hexdigest()
    assert result["alarms"] == len(alarms) == 14
    native = native_report(project, data, alarms)
    assert native == result["fixed_native_geometry_and_power"]
    focused = result["focused_support"]
    assert focused["status"] == "MEASURED" and focused["physical_support_from_native"] == native
    for pol in ("VV", "VH"):
        plan, receipt = focused["plans"][pol], focused["receipt"][pol]
        assert plan["tiles"] == receipt["required_tiles"] == receipt["network_tiles"] == 8
        assert plan["wave_bytes"] + plan["metadata_bytes"] == plan["full_plan_bytes"] == receipt["network_bytes"]
        assert receipt["network_failures"] == receipt["unrequested_missing_tiles"] == 0
        assert receipt["network_bytes"] <= focused["limit_per_pol"]
    prior = read(PUBLIC / "denmark_october_wake_probe" / "measurement.json")
    legacy, extended = focused["legacy"], focused["offset_lines"]
    assert legacy["finite_vv"] == prior["grd_finite"] == legacy["dual_finite"]
    assert legacy["dual_finite_and_near_rd_core"] == prior["common_finite"]
    assert extended["lines"] == len(alarms) * ANGLES * len(PARALLEL_OFFSETS)
    assert extended["points"] == extended["lines"] * len(RADII) * 3
    assert extended["dual_finite_and_near_rd_core"] <= extended["dual_finite"]
    assert extended["complete_with_90deg_and_parallel_controls"] == extended["alarms_with_a_complete_controlled_line"] == 0
    assert native["fixed_neighborhood"]["both_inside_and_range_residual_agrees_within_one_sample"] == 1
    assert not result["ais_input"] and result["raw_network_bytes_new"] == 0
    assert result["admitted_formal_area_km2"] == 0 and not result["fitted_wake_or_position"]
    return {
        "offline_native_geometry_and_power_recomputed": True,
        "fixed_position_fingerprint_recomputed": True,
        "focused_image_receipts_and_legacy_totals_reconciled": True,
        "observed_focused_image_bytes": sum(row["network_bytes"] for row in focused["receipt"].values()),
        "new_optical_or_radar_image_bytes_for_offline_verification": 0,
        "stable_native_range_and_strict_focused_control_eligible_total": 0,
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.project, arguments.data), indent=2))
