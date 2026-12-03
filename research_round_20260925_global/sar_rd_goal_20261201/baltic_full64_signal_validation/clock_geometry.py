"""Recompute the two-burst nominal beam geometry under the wider full-header clock guard."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from validate_bursts import GROUPS, HERE, MAX_TIME_MODEL_S, SIGNAL_BYTES, WINDOW_PULSES, persist

PREVIOUS = HERE.parent / "baltic_azimuth_support"
sys.path.insert(0, str(PREVIOUS))
import azimuth_support as geometry


def run(ocean):
    previous_bytes = (PREVIOUS / "azimuth_support.json").read_bytes()
    previous = json.loads(previous_bytes)
    geometry.SOURCE_TIME_SLACK_S = MAX_TIME_MODEL_S
    geometry.PLAN_TARGETS = (3000,)
    result = geometry.run(ocean)
    new = result["fixed_range_plans"]["3000"]["unique_polish_sea_area_km2"]
    old = previous["fixed_range_plans"]["3000"]["unique_polish_sea_area_km2"]
    requested = ["range_only", "range_wet_nominal_tops_64_pulses", "range_wet_zero_doppler_64_pulses"]
    return {"previous_policy_timing_assumption_s": previous["unmeasured_pulse_timing_assumption_s"],
            "new_policy_timing_assumption_s": result["unmeasured_pulse_timing_assumption_s"],
            "before_nominal_km2": {name: old[name] for name in requested},
            "after_nominal_km2": {name: new[name] for name in requested},
            "new_minus_old_nominal_km2": {name: new[name] - old[name] for name in requested},
            "metadata_only_transferred_bytes": result["cumulative_metadata_bytes"],
            "preceding_geometry_receipt_sha256": sha256(previous_bytes).hexdigest(),
            "actual_beam_calibrated": False, "actual_common_search_km2": None,
            "actual_scored_detection_area_km2": None}


def attach_signal(output, waveform):
    receipt = json.loads(output.read_bytes())
    data = waveform.read_bytes()
    signal = json.loads(data)
    if signal["state"] != "both_group_signal_diagnostics_complete":
        raise ValueError("Both complete burst diagnostics are needed before coupling radio support")
    groups = signal["groups"]
    all_support = signal["total_received_science_body_bytes"] == SIGNAL_BYTES
    windows_total = 0
    for g in GROUPS:
        entry = groups[str(g)]
        timing_good = entry["timing_error_from_constant_pri_max_us"] <= receipt["new_policy_timing_assumption_s"] * 1e6
        all_packets = entry["valid_contiguous_echo_packets"] == entry["annotated_pulse_count"] == 1410
        rows = entry["acquisition"]
        all_objects = rows["received_decoded_object_count"] == rows["planned_object_count"] == 128
        transforms = entry["full64_numerical_processing"]
        lags = entry["range_compression_and_validity"]["available_rc_lags_per_pulse"]
        starts = entry["annotated_pulse_count"] - WINDOW_PULSES + 1
        coverage = transforms["numerically_valid_64_pulse_range_windows"]
        all_start_lags = coverage == starts * lags and transforms["time_starts_with_all_range_columns_valid"] == starts
        all_support &= (timing_good and all_packets and all_objects and all_start_lags)
        windows_total += coverage
    area = receipt["after_nominal_km2"]["range_wet_nominal_tops_64_pulses"] if all_support else None
    receipt.update(signal_validation_receipt_sha256=sha256(data).hexdigest(), both_bursts_all_science_support=all_support,
                   total_numerically_valid_64_pulse_range_windows=windows_total,
                   numerically_processed_sea_union_conditional_on_nominal_tops_km2=area,
                   numerically_processed_complete_500m_sea_cells_conditional_on_nominal_tops=round(area / .25)
                   if area is not None else None)
    persist(output, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path, nargs="?")
    parser.add_argument("--combine-with-signal", action="store_true")
    args = parser.parse_args()
    path = HERE / "clock_geometry.json"
    if args.combine_with_signal:
        computed = attach_signal(path, HERE / "signal_validation.json")
    else:
        if args.ocean is None:
            parser.error("the existing Natural Earth input GeoJSON path is required")
        computed = run(args.ocean)
        persist(path, computed)
    print(computed, flush=True)
