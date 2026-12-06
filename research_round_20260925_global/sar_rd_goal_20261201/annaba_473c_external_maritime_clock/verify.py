"""Verify the external metadata receipt and preserve the limits of every evidence class."""
from datetime import datetime
import json
from pathlib import Path
import re


data = json.loads((Path(__file__).resolve().parent / "receipt.json").read_text(encoding="utf8"))
assert data["parent"].endswith("_02A342_473C.SAFE")
assert data["newly_scoreable_scenes"] == data["qualifying_moving_vessel_references"] == 0
assert data["qualifying_empty_water_coverage_km2"] is None
assert data["photo_bytes_read"] == data["waveform_bytes_read"] == 0
assert data["footprint"]["bounds_wgs84"] == [5.808, 35.0089, 8.95, 37.2336]
start = datetime.fromisoformat(data["footprint"]["date"]["Start"].replace("Z", "+00:00"))
stop = datetime.fromisoformat(data["footprint"]["date"]["End"].replace("Z", "+00:00"))
sources = data["sources"]
photos = sources["coastal_photos"]
assert photos["photographs_read"] == 0 and len(photos["records"]) == 2
assert {row["upload_utc"][:10] for row in photos["records"]} == {"2020-06-28"}
assert {row["original_clock"][:10] for row in photos["records"]} == {"2016-05-15", "2011-07-09"}
assert {row["gps_utc"] for row in photos["records"]} == {"2016-05-15T06:23:21+00:00", None}
assert not any(row["original_camera_date_matches_scene"] for row in photos["records"])
daily = sources["daily_port_calls"]
assert daily["site"] == dict(portid="port53", portname="Annaba", ISO3="DZA", LOCODE="DZAAE")
assert daily["temporal_resolution"] == "calendar_day" and not daily["includes_per_vessel_time_or_identity"]
assert {row["date"]: row["portcalls"] for row in daily["records"]} == {"2020-06-27": 2, "2020-06-28": 1, "2020-06-29": 1}
platforms = sources["water_platforms"]
local = platforms["drifter_parent_day"]
regional = platforms["drifter_regional_positive_control"]
assert local["state"] == "verified_no_rows" and local["count"] == local["within_sar_polygon"] == 0
assert local["bounds"] == data["footprint"]["bounds_wgs84"]
assert regional["state"] == "verified_data_rows" and regional["count"] == 120 and regional["within_sar_polygon"] == 0
noaa = platforms["osmc_expanded_parent"]
assert (start - datetime.fromisoformat(noaa["start_utc"])).total_seconds() == 180
assert (datetime.fromisoformat(noaa["stop_utc"]) - stop).total_seconds() == 180
if noaa["state"] == "access_failed_or_unrecognized":
    assert noaa["count"] is None and "within_sar_polygon" not in noaa
catalogues = sources["open_tide_catalogues"]
assert catalogues["ioc_station_list_count"] > 1000 and catalogues["ioc_algeria_or_annaba_count"] == 0
for kind in ("rlr", "met"):
    assert catalogues[kind]["stations"] > 1000 and catalogues[kind]["annaba_name_matches"] == 0


def verify_evidence(value):
    if isinstance(value, dict):
        if set(("http", "bytes", "sha256")).issubset(value):
            if value["http"] is not None:
                assert value["bytes"] > 0 and re.fullmatch(r"[0-9a-f]{64}", value["sha256"])
            else:
                assert value["bytes"] == 0 and value["sha256"] is None
            assert not re.search(r"(?:\?|&)(?:sig|token|access_token)=", value["url"], re.IGNORECASE)
        for child in value.values():
            verify_evidence(child)
    if isinstance(value, list):
        for child in value:
            verify_evidence(child)


verify_evidence(data)
print("Verified dated photo exclusions, one aggregate port call, 0 local versus 120 regional drifter rows, and tide-catalogue scope.")
