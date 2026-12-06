"""Check SOCAT scene coverage, clocks, response scopes and the 44A7 real-ship control."""
from datetime import datetime
import json
from pathlib import Path
import re


data = json.loads((Path(__file__).resolve().parent / "receipt.json").read_text(encoding="utf8"))
assert data["new_qualifying_ship_points"] == data["new_formal_evaluations"] == data["native_waveform_bytes"] == 0
scenes = {scene["code"]: scene for scene in data["scene_records"]}
assert set(scenes) == {"44A7", "5996", "E642", "D3C7", "82C1", "473C", "ADC5", "2AE9", "D14F", "C7E5", "CAB1",
                       "3244", "3AED", "F2A8", "C1E0"}
date = datetime.fromisoformat
for scene in scenes.values():
    for q in ("parent_time_padding_180s", "regional_time_padding_900s"):
        view = scene[q]
        seconds = int(re.search(r"(\d+)s$", q)[1])
        assert (date(scene["start_utc_from_id"]) - date(view["begin_utc"])).total_seconds() == seconds
        assert (date(view["end_utc"]) - date(scene["stop_utc_from_id"])).total_seconds() == seconds
        assert view["inside_exact_parent"] == 0
        assert view["request"]["http"] == (200 if view["rows"] else 404)
        assert sum(view["types"].values()) == view["rows"]
        assert re.fullmatch(r"[0-9a-f]{64}", view["request"]["sha256"])
    assert scene["parent_time_padding_180s"]["rows"] == 0
assert scenes["5996"]["regional_time_padding_900s"]["types"] == {"Mooring": 1}
assert all(case["regional_time_padding_900s"]["rows"] == 0 for key, case in scenes.items() if key not in {"5996", "44A7"})
a = scenes["44A7"]
assert a["parent_date"]["rows"] == a["parent_date"]["inside_exact_parent"] == 0
near = a["regional_time_padding_900s"]
all_day = a["regional_date"]
assert near["rows"] == 30 and near["types"] == {"Ship": 30} and near["unique_platform_cruise_count"] == 1
assert all_day["rows"] == 402 and all_day["types"] == {"Ship": 402} and all_day["unique_platform_cruise_count"] == 1
assert all_day["inside_exact_parent"] == 0 and near["inside_exact_parent"] == 0
assert abs(near["nearest_to_parent_km"] - 111.215) < .2
assert abs(all_day["nearest_to_parent_km"] - 26.3863) < .2
print("Verified 15 scene receipts and the 44A7 ship observations, including positive same-clock regional retrieval and spatial exclusion.")
