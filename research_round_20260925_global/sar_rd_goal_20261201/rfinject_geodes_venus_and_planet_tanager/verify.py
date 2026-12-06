"""Offline check of anonymous metadata receipts and eligibility counts."""

from hashlib import sha256
import json
from pathlib import Path
import re


HOME_DIR = Path(__file__).resolve().parent


def read(name):
    raw = (HOME_DIR / name).read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def valid(receipt):
    return receipt["http"] == 200 and receipt["bytes"] > 0 and bool(re.fullmatch(r"[a-f\d]{64}", receipt["sha256"]))


def main():
    main, main_sha = read("receipt.json")
    agea, agea_sha = read("agea_receipt.json")
    assert main["rf_parent_count"] == 145 and main["formal_score"] is False
    assert main["native_radar_bytes"] == main["original_pixels_read"] == main["independent_water_km2"] == 0
    p = main["planet"]
    assert valid(p["root_receipt"]) and len(p["subcollections"]) == 9
    catalog = [k for c in p["subcollections"].values() for k in c["ids"]]
    assert len(catalog) == 276 and len(set(catalog)) == p["products"] == 153
    assert all(valid(x["receipt"]) for x in p["subcollections"].values())
    assert p["row_count"] == len(p["same_day_join"]) == 23
    assert len(p["item_details"]) == p["unique_checked_item_count"] == 18
    assert all(valid(x["receipt"]) for x in p["item_details"].values())
    assert p["exact_time_overlap_before_geometry"] == 0
    assert all(not x["inside_180s"] and x["parent_overlap_km2"] == x["water_overlap_km2"] == 0.
               for x in p["same_day_join"])
    assert min(x["seconds_from_raw"] for x in p["same_day_join"]) == 1359.582
    assert sum(x["product"].endswith("_5996") for x in p["same_day_join"]) == 4
    ctrl = main["cnes_controls"]
    assert ctrl["positive_hits"] == 2 and ctrl["unrelated_area_hits"] == ctrl["impossible_historical_hits"] == 0
    assert ctrl["acquisition_start"] != ctrl["different_metadata_datetime"]
    assert all(valid(value) for key, value in ctrl.items() if key.endswith("_receipt"))
    c = main["cnes_cases"]
    assert len(c) == 151
    assert all(x["hit_count"] == 0 and not x["features"] and valid(x["receipt"]) for x in c.values())
    for kind in ("strict", "day"):
        assert sorted(k[-4:] for k in c if k.startswith(kind+"|")) == ["44A7", "5996", "E642"]
    assert agea["inside_nominal_radar"] and agea["pixel_size_m"] == .2
    assert agea["tile_count"] == len(agea["item_clock_audit"]) == 8
    assert agea["tiles_with_candidate_exposure_times"] == agea["engineering_water_km2"] == 0
    assert agea["image_pixels_read"] == agea["radar_signal_bytes"] == 0 and not agea["service_has_time_info"]
    assert all(valid(x["receipt"]) and not x["unclassified_time_values"]
               for x in agea["item_clock_audit"].values())
    print(json.dumps({"cnes_queries":len(c), "planet_unique_items": p["products"], "agea_tiles":agea["tile_count"],
                      "sha256": {"receipt.json": main_sha, "agea_receipt.json": agea_sha}}))


if __name__ == "__main__":
    main()