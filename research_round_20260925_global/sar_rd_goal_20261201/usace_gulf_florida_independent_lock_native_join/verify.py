"""Verify public-only scope and replicate counts from the small stored receipt."""

from datetime import datetime
import json
from pathlib import Path


data = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
scope = data["nationwide_ordinary_candidate_screen"]
assert scope["nationwide_official_lock_features"] == 234
assert scope["ordinary_public_native_mothers"] == 145 and scope["pair_tests"] == 234 * 145
assert scope["pairs_intersecting_with_0_003_degree_buffer"] == 0
ids = {"GI-03": {"F160", "AC35"}, "GI-04": {"F160", "AC35"}, "CN-21": {"D3B4"}, "GI-13": set()}


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


for site, nominal in ids.items():
    r = data["independent_ship_lock_sources"][site]
    assert r["official_response_rows"] == r["official_usable_interval_rows"] > 400
    assert r["mirror_same_upstream_total_rows"] > r["official_response_rows"]
    retained = r["matched_live_official_lockages"]
    assert {val["raw_product"][-4:] for val in retained} == nominal
    for row in retained:
        official, = row["independent_official_lock_intervals"]
        a, b = map(utc, official["utc"])
        c, d = map(utc, row["asf_raw_utc"])
        assert a <= c <= d <= b
        vh, vv = [row["same_datatake_focused_burst"][p] for p in ("VH", "VV")]
        assert vh["physical_burst"] == vv["physical_burst"] and vh["utc"] == vv["utc"]
        u, v = map(utc, vh["utc"])
        assert a <= u <= v <= b
assert set(data["anonymous_asf_S1D_zip_range_checks"]) == {"F160", "AC35", "D3B4"}
for access in data["anonymous_asf_S1D_zip_range_checks"].values():
    assert [hop["status"] for hop in access] == [307, 302]
    assert access[-1]["redirect_host"] == "urs.earthdata.nasa.gov" and not any(hop["ZIP_signature"] for hop in access)
noaa = data["NOAA_daily_AIS"]
assert noaa["listed_days"] == 181 and noaa["first_last_listed_day_utc"] == ["2026-01-01", "2026-06-30"]
for date, outcome in noaa["november_target_day_presence_and_june_binary_positive_control"].items():
    assert outcome["status"] == (206 if date.endswith("06-30") else 404)
    assert outcome["zstd_signature"] == date.endswith("06-30")
assert data["native_L0_payload_verified"] is data["individual_data_saved"] is False
assert data["new_scored_area_km2"] == 0 and data["independent_full_scene_score"] is None
print("Verified official lock locations, five conditioned captures, three actual bursts, and NOAA coverage")
