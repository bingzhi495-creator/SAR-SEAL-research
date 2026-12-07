"""Verify each real applied range and local processed-pixel count."""

import json
from pathlib import Path


x = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
targets = {"F160": (2, 218, 104, "F22A"), "AC35": (1, 201, 98, "B96C"), "D3B4": (1, 176, 68, "213F")}
total = 0
for key, (blocks, vv, vh, suffix) in targets.items():
    site = x["sites"][key]
    assert site["GRD"].endswith(suffix)
    for channel, median in (("VV", vv), ("VH", vh)):
        window = site["channels"][channel]
        assert window["header"]["status"] == 206
        assert len(window["decoded_tiles"]) == blocks
        assert window["size"] == [25, 25] and window["nonzero_samples"] == 625
        assert window["median_unscaled_DN"] == median
        assert sum(t["samples_from_tile"] for t in window["decoded_tiles"]) == 625
        for block in window["decoded_tiles"]:
            receipt = block["receipt"]
            assert receipt["status"] == 206 and receipt["bytes"] > 0 and receipt["content_range"]
            total += receipt["bytes"]
assert total == x["compressed_tile_bytes_total"] == 10_062_050
assert x["local_cog_imagery_only"] and x["processed_amplitude_without_phase"]
assert x["new_native_RD_or_whole_scene_score"] is None and x["source_pixels_persisted"] is False
print("Verified three same-pass lock-local GRD products, two channels each, and eight actual tiles")
