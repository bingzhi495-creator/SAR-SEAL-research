"""Verify the saved anonymous catalogue receipts without Internet access."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
EXPECTED = {"NASA": 145, "EnMAP": 91, "Carbon Mapper": 145, "INPE": 145}
CONTROL_KEYS = {
    "C2076087338-LPCLOUD", "C3306888411-LPCLOUD", "C4076410273-ORNL_CLOUD",
    "C4187075396-LPCLOUD", "Carbon Mapper", "EnMAP", "CB4-PAN5M-L2-DN-1",
    "CB4-PAN5M-L4-DN-1", "CB4A-WPM-L2-DN-1", "CB4A-WPM-L4-DN-1",
}


def valid_receipt(receipt):
    return receipt["http"] == 200 and receipt["bytes"] > 0 and bool(
        re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"])
    )


def read_report(name, sources, controls):
    payload = (HERE / name).read_bytes()
    report = json.loads(payload)
    rows = report["per_query_receipts"]
    assert report["parent_count"] == 145 and report["parent_with_nominal_water"] == 43
    assert report["temporal_pad_seconds"] == 180
    assert report["formal_independent_score"] is False
    assert not any(report[k] for k in ("newly_reviewed_search_water_km2", "optical_pixels_read",
                                       "raw_radar_samples_read", "intersections"))
    assert set(report["controls"]) == controls
    assert set(report["summary"]) == set(sources)
    assert Counter(key.split("|", 1)[0] for key in rows) == sources
    for source, tally in report["summary"].items():
        results = [v for k, v in rows.items() if k.startswith(source + "|")]
        assert sources[source] == len(results) == tally["requests"] == tally["success"]
        assert tally["bytes"] == sum(r["receipt"]["bytes"] for r in results)
        assert not any(tally[k] for k in ("errors", "returned_by_collection", "unusable_geometry",
                                          "exact_geometry_intersections", "nominal_water_intersections",
                                          "exact_time_nominal_water"))
    for row in rows.values():
        assert valid_receipt(row["receipt"])
        assert row["receipt"]["cmr_hits"] in (None, 0)
        assert not any(row[k] for k in ("returned", "returned_by_collection", "unusable_geometry", "intersections"))
    for check in report["controls"].values():
        assert check["item"] and check["returned_at_positive_time"] > 0
        assert check["no_mission_control"]["cmr_hits"] in (None, 0)
        assert all(valid_receipt(check[k]) for k in ("source_check", "combined_control", "no_mission_control"))
    return report, sha256(payload).hexdigest()


def main():
    first, first_sha = read_report("receipt.json", {k: n for k, n in EXPECTED.items() if k != "INPE"},
                                  {key for key in CONTROL_KEYS if not key.startswith("CB4")})
    final, final_sha = read_report("receipt_inpe.json", EXPECTED, CONTROL_KEYS)
    rows = final["per_query_receipts"]
    baseline = first["per_query_receipts"]
    comparison = {k: v for k, v in rows.items() if not k.startswith("INPE|")}
    assert comparison.keys() == baseline.keys()
    unchanged = 0
    for key, old in baseline.items():
        if key.startswith("NASA|"):
            # CMR includes a changing feed.updated timestamp in otherwise empty results.
            new = comparison[key]
            assert {k: v for k, v in old.items() if k != "receipt"} == {
                k: v for k, v in new.items() if k != "receipt"
            }
            assert all(old["receipt"][k] == new["receipt"][k] for k in ("http", "bytes", "cmr_hits"))
        else:
            assert old == comparison[key]
            unchanged += 1
    assert first["summary"] == {k: v for k, v in final["summary"].items() if k != "INPE"}
    summary = {"completed_case_requests": len(rows), "repeated_equal_case_results": len(baseline),
               "repeated_byte_identical_receipts": unchanged,
               "controls": len(CONTROL_KEYS), "case_metadata_bytes": sum(x["receipt"]["bytes"] for x in rows.values()),
               "file_digests_sha256": {"receipt.json": first_sha, "receipt_inpe.json": final_sha}}
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()