"""Verify stored source scope and the narrow zero-area result."""

from pathlib import Path
import json


def none_within_500(section):
    for row in section.values():
        assert row["contained"] == row["within_250_m"] == row["within_500_m"] == 0
        assert row["nearest_m"] is None or row["nearest_m"] > 500


def main():
    result = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
    geometry = result["scan_geometry"]
    assert geometry["cells"] == {"1": 3310, "4": 6602, "union": 9673}
    assert geometry["cells"]["union"] * 0.0625 == 604.5625
    assert geometry["cell_membership_matches_declared_union"]
    current, historical = result["dea_registers"]
    assert current["classified"]["sea_rows"] == 736
    assert current["classified"]["active_on_date"] == 663
    assert historical["classified"] == {"sea_rows": 14}
    assert current["source"]["bytes"] + historical["source"]["bytes"] == 3859593
    assert result["dea_active_wind"]["union"]["nearest_m"] == 138153.6
    assert result["dea_unregistered_zone33_stress_test"]["union"]["nearest_m"] == 40117.4
    stations = result["ocean_station_search"]
    assert stations["dmi_station_records"] == 233
    assert stations["dmi_active_positions"]["union"]["rows"] == 138
    assert stations["dmi_active_positions"]["union"]["nearest_m"] == 26041.8
    assert stations["dmi_time_and_bbox_observations"] == 0
    assert stations["smhi_station_records"] == 33
    assert stations["smhi_date_valid_nonmobile_stations"]["union"]["rows"] == 5
    sweden = result["swedish_wind_search"]
    assert sweden["bbox_rows"] == 1 and list(sweden["status_counts"].values()) == [1]
    assert sweden["commissioned_qualified"]["union"]["rows"] == 0
    for section in (result["dea_active_wind"], result["dea_unregistered_zone33_stress_test"],
                    stations["dmi_active_positions"], stations["smhi_date_valid_nonmobile_stations"],
                    sweden["commissioned_qualified"]):
        none_within_500(section)
    assert result["waveform_bytes_read"] == result["new_detector_runs"] == 0
    assert result["newly_certified_false_alarm_area_km2"] == 0
    assert not result["vessel_data_read"]
    print("Verified 9,673 ordinary cells, named source coverage and zero new certified area.")


if __name__ == "__main__":
    main()