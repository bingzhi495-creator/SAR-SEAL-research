"""Verify the scope and measured results of the independent DD75 evidence checks."""
import json
from pathlib import Path

r=json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
d=r["independent_paths"]
assert r["radar_scope"]["radar_clock_utc"] == ["2022-10-25T16:15:27.000Z","2022-10-25T16:15:59.000Z"]
assert r["radar_scope"]["fira_burst_utc"] == ["2022-10-25T16:15:27.650Z","2022-10-25T16:15:30.738Z"]
n=d["noaa"]
assert n["bytes"]==4_880_870 and n["archive_rows"]==178_440
full,sub=(n["areas"][k] for k in ("DD75","Fira_3289_IW1"))
assert full["daily_platform_count_by_type"]=={"5":3} and full["shortest_ship_time_gap_to_DD75_mid_s"]==2657
assert sub["daily_platform_count_by_type"]=={} and sub["shortest_ship_time_gap_to_DD75_mid_s"] is None
for result in (full,sub):
    assert result["all_platforms_with_18s_resolution_no_offset"] == 0
    assert result["ship_platforms_with_18s_resolution_no_offset"] == result["ship_reports_within_180s_of_DD75_mid"] == 0
p = d["IMF"]
assert p["date_rows"] == 23 and not p["all_covered_port_names"]
assert p["rows_at_preset_ports"]["Lavrion"] == 0
assert all(p["rows_at_preset_ports"][k] is None for k in ("Santorini","Thira","Naxos","Paros","Mykonos","Syros"))
c = d["webcams"]["tested_public_indexes"]
assert len(c)==3 and all(x["status"]==200 and x["matching_index_rows"]==0 for x in c.values())
for k in ("sentinel-2-l2a_near", "sentinel-2-l2a_day", "landsat-c2-l2_near"):
    assert d[k]["catalogue_rows"]==d[k]["intersect_exact_radar_footprint"]==0
l = d["landsat-c2-l2_day"]
assert l["catalogue_rows"]==l["intersect_exact_radar_footprint"]==3
assert abs(l["closest_scene_clock_difference_seconds"]-26144.943771)<1e-6
assert d["AIS_publications"]["Piraeus_dataset"]["end"]=="2019-12-26"
assert d["AIS_publications"]["AegeaNET_general_archive"]["begin"]=="2025-01"
assert not d["AIS_publications"]["EMODnet_raw_access_policy"]["public_raw_NMEA_established"]
assert r["complete_independent_census_area_km2"]==r["independent_ship_centres_added"]==0 and r["formal_score"] is None
print("Verified the exact radar clocks, eight bounded source lines, and zero independent census admission.")
