"""Check the saved Oulu shoreline georeference from public control points."""
import json

from georeference import HERE, compute


def verify():
    fixed = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
    computed = json.loads(json.dumps(compute(), allow_nan=False))
    assert fixed.keys() == computed.keys()
    assert len(computed["controls"]) == 6
    assert max(row["leave_one_out_m"] for row in computed["controls"]) < 14
    for port, margin, expected_shift in (("OR102", 25, 10.43), ("NS201", 35, 7.36)):
        found = computed["berth_references"][port]
        expected = fixed["berth_references"][port]
        for a, b in zip(found["representative_lat_lon"], expected["representative_lat_lon"]):
            assert abs(a - b) < 1e-8
        assert abs(found["previous_to_refined_m"] - expected_shift) < 0.03
        assert found["leave_one_out_midpoint_max_m"] < margin == found["practical_reference_buffer_m"]
        assert abs(found["water_normal_deg"] - expected["water_normal_deg"]) < 0.02
    assert computed["measured_vessel_centers"] == computed["new_scored_vessels"] == computed["new_formal_area_km2"] == 0
    print("Verified: two near-shore reference segments, six held-out control checks and zero added scored vessels/area.")


if __name__ == "__main__":
    verify()
