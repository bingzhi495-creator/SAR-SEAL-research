"""Validate public receipts, reporting counts, and acquisition-join boundaries."""
import json
from pathlib import Path

from probe import PRODUCT


def verify(result):
    assert result["raw_registry_size"] == 145
    dartis = result["dartis"]
    assert (dartis["table_rows"], dartis["unique_patch_names"], dartis["unique_iw_grd_products"]) == (5515, 3621, 1063)
    assert dartis["table_rows"] == sum(dartis["rows_by_author_subset"].values())
    assert dartis["coincident_utc_days"] == 5 and dartis["same_year_raw_footprints_intersecting_patches"] == 0
    singapore = result["singapore"]
    assert (singapore["rows"], singapore["scenes_with_released_candidate_rows"], singapore["author_held_out_dates"]) == (11914, 15, 3)
    assert singapore["rows"] == sum(singapore["row_class_counts"].values())
    assert singapore["candidate_rows_inside_any_public_raw_footprint"] == 0
    sources = singapore["asf_reconstructed_products"]
    assert len(sources) == singapore["author_listed_scenes"] == 18
    for key, row in sources.items():
        assert PRODUCT.fullmatch(row["product"]) and row["product"].split("_")[4].startswith(key[-8:])
        assert row["receipt"]["status"] == 200
    for item in (dartis, singapore):
        assert item["official_acquisition_match"] == dict(same_satellite_orbit_datatake_pairs=0, exact_time_overlap_pairs=[])
    thermal = result["macvi"]
    for dataset in thermal.values():
        assert dataset["receipt"]["status"] == 200
        assert not dataset["datetime_geographic_or_acquisition_fields"] and dataset["bare_serial_filenames"]
    assert sum(dataset["frames"] for dataset in thermal.values()) == 1258
    assert sum(dataset["box_counts"].get("Vessel", 0) for dataset in thermal.values()) == 1136
    assert sum(dataset["box_counts"].get("Navigational object", 0) for dataset in thermal.values()) == 1392
    assert thermal["test_empty"]["boxes"] == 0 and result["new_native_echo_bytes"] == 0
    assert not result["formal_confirmation_scored"]


if __name__ == "__main__":
    verify(json.loads(Path(__file__).with_name("receipt.json").read_bytes()))
    print("Verified acquisition mapping, negative joins, and camera annotation scope.")
