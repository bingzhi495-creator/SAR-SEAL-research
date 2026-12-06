"""Verify the whole-area metadata screening without network access."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent


def valid(receipt):
    return receipt["http"] == 200 and receipt["bytes"] > 0 and bool(
        re.fullmatch(r"[a-f0-9]{64}", receipt["sha256"])
    )


def main():
    binary = (HERE / "receipt_final.json").read_bytes()
    r = json.loads(binary)
    assert r["complete_raw_parents"] == 145 and r["time_pad_seconds"] == 180
    assert r["formal_score"] is False and r["newly_verified_water_km2"] == 0
    assert r["pixel_bytes"] == r["radar_signal_bytes"] == 0
    assert len(r["dlr_parent_rows"]) == 145 and not r["dlr_case_failures"]
    for row in r["dlr_parent_rows"].values():
        assert valid(row["receipt"]) and row["returned"] == 0 and not row["intersections"]
    assert r["dlr_catalogue_candidates"] == r["dlr_exact_intersections"] == r["dlr_exact_ocean_intersections"] == 0
    c = r["dlr_control"]
    assert c["positive_hits"] > 0 and c["negative_hits"] == 0
    assert all(valid(c[key]) for key in ("source", "positive", "negative"))
    cmr = r["catalogues_unavailable_with_public_granules"]
    assert len(cmr) == 10
    assert all(valid(x["receipt"]) and x["receipt"]["CMR-Hits"] == "0" and x["anonymous_returned_entries"] == 0
               for x in cmr.values())
    noaa = r["noaa_events"]
    assert len(noaa) == 27 and valid(r["noaa_root"])
    assert all(valid(event["receipt"]) for event in noaa.values())
    assert r["noaa_dated_folders"] == sum(len(x["dated"]) for x in noaa.values()) == 167
    assert r["noaa_undated_folders"] == sum(len(x["undated"]) for x in noaa.values()) == 15
    assert all("Pre_Event" in folder for event in noaa.values() for folder in event["undated"])
    pairs = r["noaa_conservative_time_candidates"]
    counts = Counter(x["folder"].split("/", 1)[0] for x in pairs)
    bounds = r["noaa_official_event_bounds"]
    assert len(pairs) == 12 and len({pair["radar"] for pair in pairs}) == len(bounds) == 5
    assert counts == {"2023_Hurricane_Idalia": 2, "2024_Hurricane_Francine": 3,
                      "2024_Hurricane_Helene": 3, "2025_Hurricane_Erin": 2, "2025_Texas_Flood": 2}
    assert all(valid(value["receipt"]) for value in bounds.values())
    for pair in pairs:
        assert pair["event_geographic_intersection"] is False
        west, south, east, north = pair["radar_bbox"]
        event = pair["folder"].split("/", 1)[0]
        for x0, y0, x1, y1 in bounds[event]["boxes"]:
            assert east < x0 or x1 < west or north < y0 or y1 < south
    print(json.dumps({"source_parents": 145, "dated_noaa_folders": 167, "noaa_date_candidate_pairs": len(pairs),
                      "independent_verified_water_km2": 0, "receipt_sha256": sha256(binary).hexdigest()}))


if __name__ == "__main__":
    main()