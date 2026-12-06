"""Independently check paired DN aggregation, native geographic replay and transport receipts."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


previous = ROOT.parent / "annaba_473c_grd_fixed_check" / "receipt.json"
r = load(ROOT / "receipt.json")
vv = load(previous)
assert r["product"] == vv["product"] and r["product"].endswith("_E297.SAFE")
assert r["vv_public_receipt_sha256"] == sha256(previous.read_bytes()).hexdigest()
assert r["historical_visual_sha256"] == vv["optical_anchor_source_sha256"]
native = r["native_study_pure_geometry_check"]
native_code = ROOT.parent / "annaba_473c_native_jetty_controls" / "study.py"
assert native["geometry_code_sha256"] == sha256(native_code.read_bytes()).hexdigest()
assert native["point_count"] == 11 and native["max_utm32_round_trip_distance_m"] <= .01
assert native["order"] == vv["fixed_sites"] + vv["control_sites"]
assert native["public_geometry_only"] and native["waveform_bytes_read"] == 0
header = r["vh_annotation"]
assert header["polarisation"] == "VH" and vv["geolocation"]["polarisation"] == "VV"
assert all(header[k] == vv["geolocation"][k] for k in
           ("missionId", "absoluteOrbitNumber", "missionDataTakeId", "startTime", "stopTime", "dims", "nominal_pixel_spacing_m"))
assert header["evidence"]["bytes"] == 1948332 and header["evidence"]["status"] == 200
delivery = r["vh_image_delivery"]
assert delivery["tiff_annotation_tiepoints"] == 231 and len(delivery["tiles"]) == 1
assert max(delivery["tiff_annotation_max_col_row_lon_lat_height_delta"]) < 1.e-9
assert delivery["transmitted_bytes"] == sum(chunk["bytes"] for chunk in delivery["byte_receipts"]) == 1208190
for chunk in delivery["byte_receipts"]:
    start, stop, total = map(int, re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", chunk["content_range"]).groups())
    assert 0 <= start <= stop < total == delivery["full_asset_bytes"]
    assert chunk["bytes"] == stop - start + 1
    assert re.fullmatch(r"[a-f0-9]{64}", chunk["sha256"])

for branch, record in r["vh"].items():
    recovered = r["matched_geographic_and_pixel_support"][branch]
    assert recovered["matched_rounded_centres"] == 11 and recovered["fully_positive_masks_both_channels"]
    assert recovered["matching_labels"] == native["order"]
    assert recovered["max_vh_minus_vv_centre_distance_px"] == 0
    assert record["held_global_median_p95_max_m"] == vv["models"][branch]["held_global_median_p95_max_m"]
    for label, site in record["locations"].items():
        counterpart = vv["models"][branch]["locations"][label]
        assert site["centre_col_row"] == counterpart["centre_col_row"]
        assert {k: q["n"] for k, q in site["windows"].items()} == {"7": 49, "11": 121, "17": 289}
        assert all(site["windows"][k]["n"] == counterpart["windows"][k]["n"] for k in site["windows"])
    for fixed, sizes in record["relative_to_nine_sea_windows"].items():
        for width, metrics in sizes.items():
            for stat, outcome in metrics.items():
                dn = record["locations"][fixed]["windows"][width][stat]
                sea = [record["locations"][name]["windows"][width][stat] for name in vv["control_sites"]]
                assert outcome["rank"] == 1 + sum(x > dn for x in sea) == 1
                assert outcome["ties"] == sum(x == dn for x in sea) == 0
                assert outcome["candidates"] == 1 + len(sea) == 10
                assert outcome["control_median_dn"] == median(sea)
                expected = round(20.0 * math.log10(dn / median(sea)), 3)
                paired = r["paired"][branch][fixed][width][stat]
                assert paired["vh_against_own_controls_db"] == outcome["against_control_median_db"] == expected
                assert paired["vh_rank"] == 1
                before = vv["models"][branch]["relative_to_nine_sea_windows"][fixed][width][stat]
                assert paired["vv_against_own_controls_db"] == before["against_control_median_db"]
                assert paired["vh_minus_vv_relative_contrast_db"] == round(expected - paired["vv_against_own_controls_db"], 3)

main = r["paired"]["near_zero_height"]
assert main["Jetee du Lion"]["11"]["p90_dn"]["vh_minus_vv_relative_contrast_db"] == -3.966
assert main["Jetee Sud"]["11"]["p90_dn"]["vh_minus_vv_relative_contrast_db"] == -7.610
assert main["Jetee Sud"]["17"]["median_dn"]["vh_against_own_controls_db"] == .543
assert r["raw_bytes_read"] == r["vessel_annotations"] == r["new_formally_scored_scenes"] == 0
print("Verified 11 equal VV/VH masks and native locations, 231 tiff/XML ties, and all matched DN contrasts.")
