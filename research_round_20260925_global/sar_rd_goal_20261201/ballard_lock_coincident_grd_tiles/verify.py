"""Verify that the saved record encodes a real focused tile and its scope."""

import json
from pathlib import Path


r = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
assert "_0151E2_205D" in r["same_datatake_GRD"]
assert r["manifest_timestamps"] == {"startTime": ["2026-11-30T02:01:14.634895"], "stopTime": ["2026-11-30T02:01:39.633148"]}
for channel, count in [("vv", 1_180_161), ("vh", 985_266)]:
    tile = r["focused_grd_tiles"][channel]
    assert tile["header"]["status"] == tile["local_compressed_tile"]["status"] == 206
    assert tile["local_compressed_tile"]["bytes"] == count
    assert tile["tile_index"] == 352 and tile["embedded_geo_tie_points"] == 210
    assert tile["tile_decoded_dimensions"] == [1024, 1024]
    assert tile["fixed_local_window_shape"] == [25, 25] and tile["local_nonzero_amplitude_count"] == 625
assert len({t["local_array_sha256"] for t in r["focused_grd_tiles"].values()}) == 2
assert r["public_lock_reference_geometry"]["model_readme_mentions_ballard_locks"]
assert r["exact_lock_chamber_scatterer_verified"] is r["scientific_Level0_retrieved"] is False
assert r["vessel_labels_admitted"] == r["formal_scored_area_km2"] == 0
print("Verified same datatake, decoded focused tile receipts, and local-evidence boundaries")
