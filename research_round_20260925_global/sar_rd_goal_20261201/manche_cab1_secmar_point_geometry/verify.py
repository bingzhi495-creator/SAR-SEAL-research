"""Verify the public CAB1 point geometry receipt against the previously read windows."""
from datetime import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
result = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
prior = json.loads((HERE.parent / "manche_cab1_secmar_operational_raw_join" / "receipt.json").read_text(encoding="utf-8"))
assert result["native_parent"] == prior["same_take_raw_parent"]
assert len(result["pulse_header_sources"]) == 2
assert sum(row["bytes"] for row in result["calibration_sources"]) == 3_072_125
assert sum(row["bytes"] for row in result["pulse_header_sources"]) == 421_334
prior_group = {row["group"]: row for row in prior["native_VH_signal_diagnostics"]}
for header, row in zip(result["pulse_header_sources"], prior["native_VH_signal_diagnostics"], strict=True):
    assert header["header_sha256"] == row["header"]["sha256"]
expected = [(19, 8770, [8747, 8793], 62.44), (22, 4372, [4348, 4395], -309.15),
            (22, 5896, [5872, 5919], -480.95)]
for event, (group, col, limits, ms) in zip(result["projected_record_locations"], expected, strict=True):
    assert event["group"] == group
    assert event["nominal_event_column_at_middle_of_measured_pulses_rounded"] == col
    assert event["point_range_sensitivity_column_bounds"] == limits
    left, right = event["already_read_rc_column_bounds_zero_based_inclusive"]
    lo, hi = limits
    assert right - left + 1 == prior_group[group]["range_cells"] == 512
    assert 0 <= lo <= col <= hi < prior_group[group]["native_shape"][1] == 19_746
    assert hi < left or lo > right
    assert event["entire_sensitivity_inside_native_fast_time"] and not event["any_sensitivity_intersects_already_read_rc_columns"]
    first, last = map(datetime.fromisoformat, event["first_and_last_packet_utc"])
    assert first == datetime.fromisoformat(prior_group[group]["first_last_packet_utc"][0])
    assert last == datetime.fromisoformat(prior_group[group]["first_last_packet_utc"][1])
    zero = datetime.fromisoformat(event["static_zero_doppler_utc"])
    assert abs(1000 * (first - zero).total_seconds() - ms) < 0.011
    assert ms == event["first_group_receive_minus_static_zero_doppler_ms"]
assert result["independent_ship_positions_at_exposure"] == result["additional_echo_sample_bytes"] == result["additional_formal_scored_area_km2"] == 0
assert result["local_georeferenced_measured_area_km2"] is result["unambiguously_illuminated_event_points"] is result["independent_whole_scene_score"] is None
print("Verified three already-read range-window exclusions, both packet clocks and the unscored scope.")

