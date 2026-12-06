"""Validate the 44A7 public metadata receipt and recompute blind review aggregates."""
import json
from math import isclose
from pathlib import Path

from probe import NAMES, review


receipt = json.loads(Path(__file__).with_name("receipt.json").read_bytes())
assert receipt["product"].endswith("_44A7")
assert json.loads(json.dumps(review())) == receipt["review"]
scope = receipt["review"]
assert scope["by_source"]["103D"]["both_vessel_like"] == 0
assert scope["by_source"]["E717"]["both_vessel_like"] == scope["matched_vessel_like_in_ais_neighbourhood"] == 2
assert scope["matched_vessel_like_without_ais_neighbourhood"] == scope["added_external_vessel_references"] == 0
assert isclose(scope["agreement"]["50"]["mark_set_dice"], 20/28)
assert isclose(scope["agreement"]["100"]["mark_set_dice"], 24/28)

for name in NAMES:
    catalogue = receipt["catalogue"][name]
    assert catalogue["control"]["status"] == 200 and catalogue["control"]["usable_footprints"] == 1
    for mode in ("raw_plus_180_s", "full_day"):
        result = catalogue[mode]
        assert result["status"] == 200 and len(result["sha256"]) == 64
        assert result["returned_items"] == result["overlapping_items"] == 0 and not result["incomplete_target_page"]

astronaut = receipt["catalogue"]["ISS"]
assert astronaut["control"]["dataset"]["valid_nonempty_polygon"]
registered = astronaut["registered_footprints"]
assert registered["complete_public_tile_reads"] and registered["day_overlaps"] == registered["near_overlaps"] == 0
assert len(registered["tile_receipts"]) == 4 and sum(row["features"] for row in registered["tile_receipts"]) == 763
assert -7 < receipt["solar_geometry"]["approximate_deg_range"][0] < receipt["solar_geometry"]["approximate_deg_range"][1] < -3
assert not receipt["scored"] and receipt["scientific_echo_bytes"] == receipt["optical_image_pixel_bytes"] == 0
print("Verified the catalogue responses, linked model-reader consistency, and zero scored references.")
