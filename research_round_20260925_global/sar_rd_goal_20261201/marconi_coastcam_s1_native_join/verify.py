"""Validate fixed Marconi public source coverage offline."""
from datetime import datetime
import json
from pathlib import Path


d = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
optical = d["usgs"]
assert optical["complete_csv"]["status"] == 200 and optical["complete_csv"]["bytes"] == 9_101_359
assert optical["csv_rows"] == 81_250
assert sum(optical["snapshots_by_year_and_camera"].values()) == 16_212
assert optical["calibration_lists_intrinsic_and_extrinsic"] is True
assert len(optical["controls"]) == 2
assert {tuple(r["dimensions"]) for r in optical["controls"]} == {(2448, 2048)}
assert {r["format"] for r in optical["controls"]} == {"JPEG"}
assert [r["iw_records"] for r in d["cmr_groups"]] == [10, 20, 15, 21]
assert d["within_180_seconds"] == 0
assert [r["id"] for r in d["closest_public_metadata"][:2]] == ["G2028375321-ASF", "G2033189010-ASF"]
for r in d["closest_public_metadata"]:
    a, b = (datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() for s in r["times"])
    t = r["nearest_snapshot_epoch"]
    assert round(max(a-t, t-b, 0), 6) == r["snapshot_gap_seconds"] >= 298
for visit in d["anonymous_delivery"]:
    assert [step[-1] for step in visit["handoffs"]] == [307, 302, 401]
    assert visit["last_prefix_bytes"] == 27 and visit["raw_zip_magic"] is False
assert d["snapshots_reviewed_for_vessel_count"] == d["matched_scientific_samples"] == d["formal_area_km2"] == 0
print("Verified: 16,212 timestamped camera records; 66 IW RAW catalogue records; no synchronous first frames or scored area.")
