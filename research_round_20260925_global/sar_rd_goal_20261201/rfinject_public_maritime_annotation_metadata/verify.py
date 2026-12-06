"""Verify the bounded archive receipts without reading original data."""

from pathlib import Path
import json


def main():
    data = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
    assert data["parent_count"] == 145 and data["window_seconds"] == 180
    main_source = data["WaterScenes"]
    assert main_source["pair_count"] == 7797665 == main_source["georeferenced_frame_rows"] * 145
    assert main_source["frame_metadata_rows"] == 54120
    assert main_source["frame_information_ids_without_gps_zip_member"] == 343
    assert main_source["gps_members"] == main_source["georeferenced_frame_rows"] == 53777
    assert main_source["usable_epoch_utc_days"] == 13
    assert [item["bytes"] for item in main_source["sources"]] == [18480439, 2308461]
    assert all(item["http"] == 206 for item in main_source["sources"])
    assert all(value == 0 for value in main_source["geographic_count"].values())
    assert main_source["nearest_camera_platform_to_parent_reported_if_within_5_degrees_km"] == 169.491
    for clock in main_source["clock_and_location"].values():
        assert clock["clock_pairs_within_180_s"] == clock["clock_and_platform_within_5_km_pairs"] == 0
        assert clock["smallest_clock_gap_seconds"] > 43000
    sea = data["SeaDronesSee"]
    assert sea["mirror_val_metadata_rows"] == 1547
    assert sea["mirror_val_rows_with_any_absolute_clock_or_gps_key"] == 0
    assert sea["official_example_parents_containing_point"] == 0
    assert sea["official_example_clocks_differ_s"] == 7199.824
    atlas = data["Seatizen"]
    assert atlas["sessions"] == 359 and atlas["aerial_sessions"] == 33
    assert atlas["aerial_sessions_on_any_rfinject_utc_date"] == 8
    flights = atlas["same_day_zenodo_media_metadata"]
    assert len(flights) == 8
    assert sum(flight["metadata_archive"]["bytes"] for flight in flights) == 88654486
    assert sum(flight["gps_coordinate_rows"] for flight in flights) == 1865
    assert sum(flight["camera_original_timestamp_rows"] for flight in flights) == 1865
    assert all(flight["camera_timestamp_rows_with_explicit_offset"] == 0 for flight in flights)
    assert all(flight["space_screen"]["points_inside_or_within_5_degrees_pairs"] == 0 for flight in flights)
    assert data["newly_scoreable_area_km2"] == data["newly_scoreable_vessel_references"] == 0
    assert not data["imagery_raw_radar_or_annotation_positions_persisted"]
    print("Verified public annotated scene scope, clock and geometry exclusions.")


if __name__ == "__main__":
    main()
