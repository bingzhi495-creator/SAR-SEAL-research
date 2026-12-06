"""Verify the historical optical evidence and anonymous result without point coordinates."""

import json
from pathlib import Path

import scene_context


def main():
    published = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
    offline = scene_context.receipt(None)
    assert {key: val for key, val in published.items() if key != "anonymized_candidates"} == {
        key: val for key, val in offline.items() if key != "anonymized_candidates"
    }

    controls = published["references"]
    fixed = [value for key, value in controls.items() if key.startswith("fixed_")]
    water = [value for key, value in controls.items() if key.startswith("water_")]
    assert len(fixed) == 2 and all(value["fixed_trace_contacts"] == 2 for value in fixed)
    assert len(water) == 9 and all(value["ground_class"] == "water_geography_both_dates" for value in water)
    water_distances = [distance for value in water for distance in value["distances_m"]]
    assert [min(water_distances), max(water_distances)] == [227.5, 689.5]
    assert sum(value["within_20m_of_single_date_transient_texture"] for value in water) == 1

    candidates = published["anonymized_candidates"]
    assert set(candidates) == {"anonymous_A", "anonymous_B"}
    allowed_fields = {
        "optical_scope", "ground_class", "distances_m", "fixed_trace_contacts",
        "radii_touching_fixed_trace_on_both_dates_m", "within_20m_of_single_date_transient_texture",
        "nearest_single_date_transient_texture_m",
    }
    for candidate in candidates.values():
        assert set(candidate) == allowed_fields
        assert candidate["ground_class"] == "water_geography_both_dates"
        assert candidate["fixed_trace_contacts"] == 0
        assert not candidate["within_20m_of_single_date_transient_texture"]
    assert candidates["anonymous_A"]["distances_m"] == [322.0, 325.4]
    assert candidates["anonymous_B"]["distances_m"] == [32.2, 40.3]
    assert candidates["anonymous_A"]["radii_touching_fixed_trace_on_both_dates_m"] == [350]
    assert candidates["anonymous_B"]["radii_touching_fixed_trace_on_both_dates_m"] == [50, 100, 300, 350]
    assert candidates["anonymous_A"]["nearest_single_date_transient_texture_m"] == 792.6
    assert candidates["anonymous_B"]["nearest_single_date_transient_texture_m"] == 1129.9
    assert published["newly_scoreable_scenes"] == 0
    assert published["waveform_bytes_read"] == published["optical_scene_bytes_persisted"] == 0
    print("Verified 2 historic product digests, 11 public controls, 2 coordinate-free result rows.")


if __name__ == "__main__":
    main()