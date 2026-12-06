"""Validate the saved source and exact coverage results without network access."""

from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent


def read(name):
    body = (HERE / name).read_bytes()
    return json.loads(body), sha256(body).hexdigest()


def valid(receipt):
    return receipt["http"] == 200 and receipt["bytes"] > 0 and bool(re.fullmatch(r"[a-f\d]{64}", receipt["sha256"]))


def main():
    result, main_sha = read("receipt.json")
    extra, extra_sha = read("supplement_receipt.json")
    assert result["ordinary_parent_count"] == 145
    assert result["formal_score"] is extra["formal_score"] is False
    assert not any(result[k] for k in ("new_confirmed_ship_references", "new_formal_water_km2",
                                       "image_bytes", "radar_signal_bytes", "source_label_objects_read"))
    assert not extra["source_pixels_or_radar_bytes"]
    expected = {"E642": (2, 1597., 0.), "44A7": (1, 1886., 1077.18606), "5996": (0, None, None)}
    cases = result["saocom_archived_products"]
    assert set(cases) == set(expected)
    for name, (count, gap, area) in expected.items():
        case = cases[name]
        assert case["radar_product"].endswith(name)
        assert case["strict"]["hits"] == case["plus_minus_180s"]["hits"] == 0
        assert all(valid(case[k]["receipt"]) for k in ("strict", "plus_minus_180s", "day"))
        assert len(case["entries"]) == case["day"]["hits"] == count
        assert len({tuple(i["acquisition_dedup_key"]) for i in case["entries"]}) == int(count > 0)
        for item in case["entries"]:
            assert item["seconds_from_s1"] == gap and item["parent_overlap_km2"] == area
            assert item["ocean_overlap_km2"] == 0 and item["anonymous_download_allowed"] is False
            assert item["search_allowed"] and valid(item["receipt"])
    dirs = result["saocom_plan_cycles"]
    for k, tally in {"E642": 3418, "44A7": 3113, "5996": 3153}.items():
        p = dirs[k]
        assert p["global_cycle_plans"] == tally and p["bbox_returned"] == 0 and p["known_plan_bbox_hits"] > 0
        assert all(valid(p[k]) for k in ("bbox_receipt", "global_receipt", "known_plan_bbox_receipt"))
    c = result["archive_controls"]
    assert c["known"] and not c["impossible_date_hits"]
    assert valid(c["known_receipt"]) and valid(c["impossible_date_receipt"])
    labels = result["label_sources"]
    assert labels["finland_unique_images"] == 18 and labels["finland_distinct_utc_times"] == 14
    assert labels["finland_same_day_matches_all_145"] == 1 and labels["finland_pad_matches_all_145"] == 0
    assert all(valid(page["receipt"]) for page in labels["pages"].values())
    assert labels["pages"]["mamms_access"]["anonymous_files_restricted"]
    k = extra["kattegat"]
    assert len(set(k["public_scene_ids"])) == k["scene_count"] == 49 and k["model_detections"] == 189
    assert k["any_raw_within_180_seconds"] == 0 and valid(k["receipt"])
    s = extra["shaya"]
    assert s["origin"] == "Gulf of Mexico" and s["linked_deposit_files"] == 1
    assert valid(s["public_manuscript_receipt"]) and valid(s["metadata_receipt"])
    print(json.dumps({"sha256": {"receipt.json": main_sha, "supplement_receipt.json": extra_sha},
                      "sao_archive_query_windows_passed": 9, "engineering_water_km2": 0}))


if __name__ == "__main__":
    main()