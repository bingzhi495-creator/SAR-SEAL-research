"""Independently verify bounded image receipts, time scope and visual line-end review."""
from datetime import datetime
import json
from math import dist
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def valid_digest(value):
    return re.fullmatch(r"[0-9a-f]{64}", value) is not None


receipt = load("receipt.json")
manual = load("VISUAL_REVIEW.json")
raw = next(entry for entry in receipt["sar"] if entry["name"] == receipt["acquisition"])
assert raw["online"] and all(raw["anchors_inside"].values())
matched = [item for item in receipt["sar"] if all(item["anchors_inside"].values()) and item["online"]]
assert any(item["name"].endswith("203D.SAFE") for item in matched)
assert any(item["name"].endswith("E297.SAFE") for item in matched)
assert any(item["name"].endswith("0438_COG.SAFE") for item in matched)
for item in receipt["same_pass_grd_delivery"].values():
    assert item["bytes"] == 101 and item["status"] == 206 and valid_digest(item["sha256"])
    assert item["content_range"].startswith("bytes 0-100/")
start = datetime.fromisoformat(raw["date"]["Start"].replace("Z", "+00:00"))
optical = receipt["optical"]
assert {item["item"] for item in optical} == set(manual["dates"])
delta = [(datetime.fromisoformat(image["datetime"]) - start).total_seconds() for image in optical]
assert delta == receipt["optical_time_from_raw_s"]
assert delta[0] < -86400 and delta[1] > 86400
for item in optical:
    assert item["resolution_m"] == [10.0, 10.0]
    assert valid_digest(item["sampled_raster_sha256"])
    total = 0
    for band in item["read_receipts"]:
        lo, hi, all_bytes = map(int, re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", band["content_range"]).groups())
        assert 0 <= lo <= hi < all_bytes == item["object_bytes"]
        assert band["bytes"] == hi - lo + 1 and valid_digest(band["sha256"])
        total += band["bytes"]
    assert total == item["transferred"] <= 6_000_000
    review = manual["dates"][item["item"]]
    shifts = {name: round(10 * dist(pixel, review[name]), 1) for name, pixel in item["anchors_xy"].items()}
    assert shifts["Jetee du Lion"] < 30 and 50 < shifts["Jetee Sud"] < 100
    print(item["item"], shifts)
assert 300 < receipt["distance_between_points_m"] < 400
assert manual["candidate_blind_to_rd"] and not manual["exact_2020_lightpole_centroid_verified"]
assert receipt["rfinject_science_bytes_read"] == 0 and receipt["scene_new_formal_score"] is None
print("Verified public fixed-neighborhood pre-admission only. Native RD and whole-water scores are unset.")
