"""Verify the small public photo and native-RD aggregate without network reads."""

import json
from math import isclose
from pathlib import Path


r = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
p = r["photo"]
g = r["geography"]
rd = r["native_rd"]
assert p["dated_frame_ids_in_archive"] == 276
assert p["frame_format"] == "JPEG" and p["frame_dimensions"] == [640, 480]
assert p["historical_photo"]["bytes"] == 29_648
assert p["gallery_nominal_time_utc"] == "2019-06-10T05:30:09+00:00"
assert p["exif_capture_date_fields_present"] is p["xmp_capture_fields_present"] is False
assert p["independently_verified_exposure_time"] is p["operator_license_for_republication_established"] is False
assert p["image_persisted"] is False
assert g["raw_product"].endswith("_2BCB") and g["site_in_mother"]
assert len(g["nearby_physical_VH_bursts"]) == 6
node = g["nearby_physical_VH_bursts"]["G3053869139-ASF"]
camera = g["nearby_physical_VH_bursts"]["G3053868896-ASF"]
assert not node["camera_point_in_burst"] and node["camera_point_distance_to_burst_km"] > 45
assert camera["camera_point_in_burst"] and camera["key"] == "066_140281_IW3"
assert g["nominal_frame_ids_within_mother_time"] == camera["nominal_frame_ids_within_catalogue_time"] == 0
assert isclose(g["gallery_time_minus_mother_end_s"], 36)
for areas in g["intersections_with_diagnostic_sector_water"].values():
    assert areas["water_in_each_burst_km2"]["G3053869139-ASF"] == 0
    assert 0 < areas["water_in_each_burst_km2"]["G3053868896-ASF"] <= areas["water_in_mother_km2"]
assert g["sector_is_possible_water_not_verified_camera_visibility_or_RD_support"] is True
assert rd["group"] == 21 and rd["first_packet_minus_catalogue_start_us"] == 4
assert rd["rd_control_shape"] == [16, 512] and rd["nonzero_finite_coefficients"] == 8192
assert rd["direct_range_compression_relative_error"] < 2e-12
assert r["new_synchronous_boat_labels"] == r["new_formal_scored_area_km2"] == 0
assert r["independent_full_scene_score"] is None
print("Verified image clock scope, nominal water intersection, and 2BCB raw group 21")
