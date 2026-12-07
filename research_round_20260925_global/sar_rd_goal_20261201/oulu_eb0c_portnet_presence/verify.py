"""Verify the fixed Oulu evidence and scoring boundary offline."""
from datetime import datetime
import json
from pathlib import Path


def time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def verify(receipt):
    start = time("2021-09-22T15:49:39Z")
    end = time("2021-09-22T15:50:12Z")
    wide = receipt["port_calls"]["FIOUL"]
    narrow = receipt["inner_window_duplicate_check"]
    assert (wide["returned_history_rows"], narrow["returned_history_rows"]) == (15, 6)
    assert wide["unique_registry_keys"] == narrow["unique_registry_keys"] == 2
    rows = wide["strict_intervals_matching_all_product_seconds"]
    assert rows == narrow["strict_intervals_matching_all_product_seconds"]
    assert {(row["port_area"], row["berth"]) for row in rows} == {("OR", "102"), ("NS", "201")}
    for row in rows:
        assert time(row["ata_utc"]) < start < end < time(row["atd_utc"])
        assert row["ata_source"] == row["atd_source"] == "Agent"

    map_check = receipt["names_and_map"]
    assert map_check["page_checked_one_indexed"] == 33
    assert set(map_check["matched_quays"]) == {"OR 102", "NS 201"}
    assert map_check["georeference_verified"] is False
    assert receipt["wfs"]["status"] == 200 and receipt["wfs"]["wfs_vector_berth_features_found"] == 0
    assert receipt["camera"]["known_still_image_index"]["status"] == 200
    assert receipt["camera"]["historical_capture_count"] == 0
    domains = receipt["port_domains"]
    assert domains["port_area_anchors_in_nominal_parent"] == 2
    assert domains["official_berth_objects_include_coordinate_fields"] is False
    footprints = domains["anchor_footprints"]
    granules = footprints["OR"]["granules"]
    assert granules == footprints["NS"]["granules"]
    assert {granule["id"] for granule in granules} == {"G2988786797-ASF", "G2988787072-ASF"}
    intended_burst = granules[0]["utc"]
    assert all(granule["utc"] == intended_burst for granule in granules)
    assert all("185108_IW2" in granule["title"] for granule in granules)

    wave = receipt["wave"]
    assert (wave["group"], wave["swath"], wave["rd_shape"]) == (1, "IW2", [32, 512])
    assert wave["contiguous_echo_packets"] == 32 and wave["native_input_nonzero_samples"] > 0
    first, last = map(time, wave["first_last_packet_utc"])
    burst_start, burst_end = map(time, intended_burst)
    assert start < burst_start < first < last < burst_end < end
    offset = round((first - burst_start).total_seconds() * 1e6, 3)
    assert offset == receipt["same_official_burst_and_raw_first_clock_error_microseconds"] == 5.0
    chunk_bytes = sum(chunk["bytes"] for chunk in wave["echo_chunks"])
    assert len(wave["echo_chunks"]) == 3 and chunk_bytes == 668_274
    assert chunk_bytes + wave["header"]["bytes"] + wave["array_metadata"]["bytes"] == 878_941
    assert wave["bounded_input_bytes"] == 878_941
    assert 0 <= wave["range_fft_relative_error"] < 2e-12
    assert 0 <= wave["doppler_fft_relative_error"] < 2e-12
    assert receipt["old_blind_domain_requires_350m_shore_erosion"] is True
    assert receipt["old_blind_exact_cells_reread"] is False
    assert receipt["new_measured_range_bins_assigned_to_berth"] is False
    assert receipt["new_scored_vessels"] == receipt["new_formal_area_km2"] == 0


if __name__ == "__main__":
    fixed = Path(__file__).with_name("receipt.json")
    verify(json.loads(fixed.read_text(encoding="utf-8")))
    print("Verified: two distinct registry keys, one official burst, 32 native VV packets, and zero scored area/vessels.")
