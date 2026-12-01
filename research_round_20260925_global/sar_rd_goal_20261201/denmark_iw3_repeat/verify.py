"""Reconcile the public burst inventory, numeric checks and reference counts."""
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
GROUPS = list(range(7, 35, 3))


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def verify():
    result = read("results.json")
    assert result["iw3_groups"] == GROUPS
    reports = result["group_records"]
    assert [r["group"] for r in reports] == GROUPS
    total = {"accepted_grid_records": 0, "all_85_windows": 0,
             "excluded_no_fast_time_support": 0, "complex_echo_samples": 0}
    timings = []
    parseval = []
    correlation = []
    widths = set()
    for group, row in zip(GROUPS, reports):
        raw = read(f"intake_{group}.json")
        enc = read(f"encoding_{group}.json")
        blind = read(f"blind_{group}_120.json")
        assert raw["group"] == enc["group"] == blind["group"] == group
        assert not blind["used_ais"] and raw["channel"] == "VH" and raw["swath"] == "IW3"
        pulses, fast_time = raw["input_shape"]
        windows, bins, columns = enc["shape"]
        assert pulses == 1410 and windows == 85 and bins == enc["fft_window"] == 64
        assert fast_time - raw["chirp_samples"] + 1 == columns == raw["valid_range_columns"]
        assert (windows-1)*enc["hop"] + bins + enc["trailing_pulses_excluded"] == pulses
        parts = blind["parts"]
        accepted = sum(p["eligible_ocean_grid_cells"] for p in parts)
        assert row["sea_cells"] == accepted
        total["accepted_grid_records"] += accepted
        total["all_85_windows"] += sum(p["all_windows_in_range"] for p in parts)
        total["excluded_no_fast_time_support"] += sum(p["incomplete_fast_time_support"] for p in parts)
        total["complex_echo_samples"] += pulses * fast_time
        widths.add(columns)
        parseval.append(enc["max_relative_parseval_error"])
        correlation.append(raw["direct_correlation_error_over_peak"])
        timings.append(enc["frequency_bin_hz"])
    assert total["all_85_windows"] <= total["accepted_grid_records"]
    assert sum(r["nominal_bracketed"] for r in reports) == result["overlap_candidate_burst_pairs"]
    assert result["unique_bracketed_in_nominal_footprints"] <= result["overlap_candidate_burst_pairs"]
    for op in ("centre", "along_azimuth_corridor"):
        combined = result["all_evaluable_burst_pairs"][op]
        unique = result["first_evaluable_per_unique_candidate"][op]
        assert sum(r["paired"][op]["evaluable"] for r in reports) == combined["evaluable"]
        assert unique["evaluable"] <= min(combined["evaluable"], result["unique_bracketed_in_nominal_footprints"])
        for summary in [r["paired"][op] for r in reports] + [combined, unique]:
            both = summary["high_at_both"]
            for channel in ("rd", "focused"):
                marginal = summary[channel]
                assert summary["evaluable"] == marginal["evaluable"]
                assert marginal["at_or_above_p95"] == both + summary["high_only_"+channel]
            assert both + summary["high_only_rd"] + summary["high_only_focused"] <= summary["evaluable"]
        for metric in ("high_at_both", "high_only_rd", "high_only_focused"):
            assert sum(r["paired"][op][metric] for r in reports) == combined[metric]
    assert result["whole_sea_detection_precision"] is None and result["whole_sea_false_alarm_rate"] is None
    return dict(groups=GROUPS, **total, valid_range_widths=sorted(widths),
                frequency_bin_hz_range=[min(timings), max(timings)],
                maximum_relative_parseval_error=max(parseval), maximum_raw_correlation_error_over_peak=max(correlation))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
