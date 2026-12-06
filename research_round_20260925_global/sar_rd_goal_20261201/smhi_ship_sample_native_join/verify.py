"""Check row coverage and scope constraints in the stable public SHARK receipt."""
from datetime import datetime, timezone
import json
from pathlib import Path

from shapely.geometry import box

from probe import join, samples


def test_sample_join():
    source = ("sample_date\tsample_time\tsample_latitude_dd\tsample_longitude_dd\n"
              "2024-10-26\t05:08\t54.5\t17.5\n"
              "2024-10-26\t05:08\t54.5\t17.5\n"
              "2024-10-26\t05:08:02\t54.5\t15.5\n"
              "2024-10-26\t16:59\t54.5\t17.5\n" )
    rows, positions, invalid, minutes = samples(source.encode())
    assert (len(rows), len(positions), invalid, minutes) == (4, 3, 0, 3)
    begin = datetime(2024, 10, 26, 5, 8, 38, tzinfo=timezone.utc)
    stop = datetime(2024, 10, 26, 5, 9, 10, tzinfo=timezone.utc)
    outcome = join(positions, begin, stop, box(16, 54, 19, 55))
    assert outcome["near_clock_positions"] == 2
    assert outcome["near_clock_and_inside_raw"] == 1
    assert outcome["exact_raw_interval_inside_including_minute_tolerance"] == 1


def verify():
    summary = json.loads(Path(__file__).with_name("receipt.json").read_bytes())
    active = summary["passes"]
    assert set(active) == {"44A7", "C1E0", "2AE9", "5996"}
    assert sum(report["official_row_count"] for report in active.values()) == 13_400
    assert sum(report.get("distinct_positions", 0) for report in active.values()) == 103
    for suffix, report in active.items():
        source = report["source_responses"]
        assert report["product"].endswith("_" + suffix)
        assert all(response["status"] == 200 and len(response["sha256"]) == 64 for response in source)
        if suffix == "5996":
            assert report["published_positions"] is None and report["unavailable_in_selected_release"] and len(source) == 2
            continue
        assert report["official_row_count"] == sum(report["rows_by_dataset"].values())
        assert len(source) == 3 and report["invalid_time_or_position_rows"] == 0
        result = report["published_positions"]
        assert result["same_day_positions"] == result["near_clock_and_inside_raw"] == 0
    assert active["44A7"]["published_positions"]["nearest_inside_time_distance_s"] == 377_318
    assert active["C1E0"]["published_positions"]["nearest_inside_time_distance_s"] == 522_293
    assert active["2AE9"]["published_positions"]["monthly_positions_inside_raw"] == 0
    assert sum(item["bytes"] for report in active.values() for item in report["source_responses"]) == 7_311_003
    assert summary["new_raw_echo_bytes"] == summary["saved_sample_coordinate_rows"] == 0
    assert not summary["formal_confirmation_scored"]


if __name__ == "__main__":
    test_sample_join()
    verify()
    print("Verified public response counts and no newly matched ship reference.")
