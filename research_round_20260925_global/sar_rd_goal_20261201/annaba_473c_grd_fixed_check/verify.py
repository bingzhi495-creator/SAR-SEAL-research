"""Audit E297 scope, equal support, raw-DN contrasts and byte receipts offline."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
historical = HERE.parent / "annaba_473c_historical_fixed_reference" / "VISUAL_REVIEW.json"
assert data["optical_anchor_source_sha256"] == sha256(historical.read_bytes()).hexdigest()
assert data["product"].endswith("_022237_02A342_E297.SAFE")
assert data["geolocation"]["polarisation"] == "VV"
assert data["geolocation"]["nominal_pixel_spacing_m"] == [10., 10.]
assert data["geolocation"]["dims"] == [19387, 25771]
delivery = data["image_delivery"]
assert delivery["tiff_annotation_tiepoints"] == 231
assert max(delivery["tiff_annotation_max_col_row_lon_lat_height_delta"]) < 1.e-9
assert len(delivery["tiles"]) == 1
for item in delivery["byte_receipts"]:
    lo, hi, total = map(int, re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", item["content_range"]).groups())
    assert 0 <= lo <= hi < total == delivery["full_asset_bytes"]
    assert item["bytes"] == hi - lo + 1 and re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
assert delivery["transmitted_bytes"] == sum(item["bytes"] for item in delivery["byte_receipts"]) == 1394585
assert set(data["fixed_sites"]) == {"Jetee du Lion", "Jetee Sud"}
assert len(data["control_sites"]) == 9
for name, model in data["models"].items():
    windows = model["locations"]
    assert set(windows) == set(data["fixed_sites"] + data["control_sites"])
    for window in windows.values():
        assert set(window["windows"]) == {"7", "11", "17"}
        for width, metrics in window["windows"].items():
            assert metrics["n"] == int(width) ** 2
            assert 0 < metrics["median_dn"] <= metrics["p90_dn"] <= metrics["max_dn"]
    for site in data["fixed_sites"]:
        for width, comparisons in model["relative_to_nine_sea_windows"][site].items():
            for stat, record in comparisons.items():
                distribution = [windows[sea]["windows"][width][stat] for sea in data["control_sites"]]
                level = windows[site]["windows"][width][stat]
                assert record["candidates"] == 10
                assert record["rank"] == 1 + sum(value > level for value in distribution)
                assert record["ties"] == sum(value == level for value in distribution)
                assert record["control_median_dn"] == median(distribution)
                assert record["against_control_median_db"] == round(20 * math.log10(level / median(distribution)), 3)
                if stat in {"p90_dn", "max_dn"}:
                    assert record["rank"] == 1 and record["ties"] == 0
    print(name, model["held_global_median_p95_max_m"])
assert data["models"]["near_zero_height"]["held_finite_count"] == 7
assert data["models"]["all_ties"]["held_finite_count"] == 56
assert data["primary_width_px"] == 11
assert data["raw_bytes_read"] == data["vessel_annotations"] == data["new_formally_scored_scenes"] == 0
print("Verified 9 matched sea comparisons, native pixel support and both fixed-site ranks across all window sizes.")
