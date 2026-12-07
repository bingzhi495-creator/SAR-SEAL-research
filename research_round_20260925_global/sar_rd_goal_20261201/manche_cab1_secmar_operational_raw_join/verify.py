"""Verify independent-operation joins and native VH real-data receipts offline."""

from datetime import datetime
import json
from pathlib import Path


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


r = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
assert r["same_take_raw_parent"].endswith("CAB1")
assert r["open_secmar_operations"]["table_rows_in_bounding_box"] == 6
cases = r["nominal_event_footprint_and_active_interval_match"]
assert len(cases) == r["active_case_count_in_parent"] == 3
for row in cases:
    assert row["operational_event_type"] == "DIV"
    assert row["joined_classifications"] == {"Navire de charge ou de servitude": 1}
    assert row["associated_floating_object_records"] == 1
    assert row["public_vessel_metadata_query"]["http"] == row["public_burst_clock_geometry_query"]["http"] == 200
    assert "?" not in row["public_vessel_metadata_query"]["source"] and "?" not in row["public_burst_clock_geometry_query"]["source"]
    start, stop = map(utc, row["alert_close_utc"])
    first, last = map(utc, row["same_datatake_focused_burst"]["VH"]["utc"])
    assert start <= first <= last <= stop
for control in r["secondary_narrow_day_catalogue_checks"].values():
    assert control["query_receipt"]["http"] == 200 and control["table_rows_in_bounding_box"] == 0
assert len(r["secondary_narrow_day_catalogue_checks"]) == 10
for row, group, delay in zip(r["native_VH_signal_diagnostics"], [19, 22], [4, 13]):
    assert row["swath"] == "IW3" and row["rd_shape"] == [32, 512]
    assert row["group"] == group and row["first_packet_minus_nominal_burst_start_microseconds"] == delay
    assert row["pulse_and_range_sample_has_no_event_point_registration"] is True
    assert max(row["range_fft_relative_error"], row["doppler_fft_relative_error"]) < 2e-12
assert sum(p["bounded_input_bytes"] for p in r["native_VH_signal_diagnostics"]) == 1_734_971
assert r["published_exposure_time_ship_point_established"] is r["complete_scene_census_established"] is False
assert r["new_formal_scored_area_km2"] == 0 and r["independent_full_scene_score"] is None
print("Verified three civil event joins, ten bounded controls, and two actual native VH windows")
