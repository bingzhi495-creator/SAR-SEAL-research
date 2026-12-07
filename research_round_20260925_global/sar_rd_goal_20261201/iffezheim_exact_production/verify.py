"""Check the two corrected range origins and bounds offline."""
from datetime import datetime
import json
from pathlib import Path


here = Path(__file__).resolve().parent
r = json.loads((here / "receipt.json").read_text(encoding="utf-8"))
old = json.loads((here.parent / "iffezheim_rhine_closed_reach_native" / "native_echo.json").read_text(encoding="utf-8"))
aux = r["instrument"]
for name, p in r["production"].items():
    assert p["L0_lineage"].endswith(name + ".SAFE")
    answer = (aux["suppression_delay_s"]-p["reference_replica_delay_s"]-aux["VV_IW1_and_IW2_swst_bias_s"])*299792458/2
    assert abs(answer-p["range_origin_increase_m"]) < 1e-9
    assert all(p[k]["status"] == 200 for k in ("manifest", "annotation_VV"))
    first = datetime.fromisoformat(old[name]["first_last_packet_utc"][0])
    before = p.get("production_downlink_attitude_utc", [p.get("production_downlink_attitude_earliest_utc")])[0]
    assert (datetime.fromisoformat(before.replace("Z", "+00:00")) <= first) == p["original_short_raw_window_bracketed_by_product_attitude"]
assert r["before_79BF_GRD_7602_uses_RAW"] == "3E49"
assert r["new_science_echo_bytes"] == r["scored_area_km2"] == 0
print("Verified: two direct lineages, two reproducible offsets, and no admitted beam support.")
