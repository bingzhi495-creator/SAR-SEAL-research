"""Verify native 5996 berth echo windows and the limited label scope."""
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
r = json.loads((HERE/"receipt.json").read_text(encoding="utf-8"))
prior = json.loads((HERE.parent/"baltic_klaipeda_actual_port_clock"/"receipt.json").read_text(encoding="utf-8"))
assert r["group"] == 14 and r["official_burst"] == "G3621647611-ASF"
assert r["native_array_shape"] == [1409, 23802] and r["native_packets"] == 1409
assert abs(r["first_pulse_minus_nominal_microseconds"]) < 2
first, last = map(datetime.fromisoformat, r["native_utc"])
nominal_stop = datetime.fromisoformat(r["nominal_geometry_clock"][1])
assert first < last < nominal_stop
assert r["technical_attitude_control"]["registered_q3_body"]["cc_count"] == 1409
assert all(row["cc_count"] == 0 for key,row in r["technical_attitude_control"].items() if key != "registered_q3_body")
expect = {"3": (25,72,4355,4408), "80a": (24,294,3631,3683),
          "100": (24,377,3443,3495), "143": (25,522,3141,3192)}
prior_case = prior["klaipeda_5996"]["metrics"]
assert set(prior_case["stable_bounded_berth_anchors"]) == set(expect)
assert prior_case["stable_pairs_with_raw_and_f02a_264937_vv_anchor_count"] == len(expect)
for key,(starts,row,lo,hi) in expect.items():
    site = r["sites"][key]
    assert all(count == 0 for model,count in site["eligible_64_pulse_starts"].items() if model.startswith("3dB"))
    assert site["eligible_64_pulse_starts"]["6dB_both"] == starts and site["wave_read_choice"] == "6dB_both"
    w = site["best_window_by_model"]["6dB_both"]
    assert [w["start"],w["last"]] == [row,row+63] and w["range_bins"] == [lo,hi]
    assert all(first <= datetime.fromisoformat(t) <= last for t in w["time_utc"])
    assert 0.014 <= w["minimum_margin_deg"] <= .015
    measured = r["waveforms"][key]
    assert measured["rd_shape"] == [64, hi-lo+1]
    assert measured["native_complex_nonzero"] > 210_000
    checks = measured["computed_checks"]
    assert checks["direct_inner_products"] == 20
    assert max(checks[name] for name in ("direct_time_relative_error", "relative_parseval_error",
                                        "direct_dft_max_relative_error")) < 1.5e-15
pairs = r["pulse_and_range_window_overlaps"]
assert [tuple(row["berths"]) for row in pairs] == list(combinations(expect,2))
assert [row["storage_chunks_shared"] for row in pairs] == [0,0,0,3,0,0]
assert all(row[a] == 0 for row in pairs for a in ("pulse_rows_shared","rd_range_bins_shared","native_cells_shared"))
echo = [source for source in r["public_inputs"] if source.get("data_class") == "echo"]
assert len(echo) == r["source_object_count"] == 20
assert sum(source["bytes"] for source in echo) == r["echo_bytes"] == 4_349_578
assert sum(source["bytes"] for source in r["public_inputs"]) == 10_735_731
assert not r["absolute_electrical_pointing_verified"] and not r["exact_production_instrument_document_read"]
assert r["new_independent_vessel_centres"] == r["new_formal_scored_water_km2"] == 0
assert r["local_georeferenced_water_area_km2"] is None
print("Verified four disjoint native windows, the shared source chunks, and limited berth evidence.")

