"""Verify local historical archive evidence and the fixed echo diagnostic."""
from hashlib import sha256
import json
from pathlib import Path

root=Path(__file__).resolve().parent
a=json.loads((root/"admission.json").read_bytes())
assert a["parent_id"].endswith("_82C1") and a["parent_covers_full_dock_proxy"]
assert a["blog"]["target_day_actions"]=={"arr":1,"dep":1}
assert a["blog"]["target_day_distinct_ships"]==1
assert a["blog"]["arrival_departure_bracket"]["anonymous_ship_count"]==1
assert a["archived_landing_page"]["vessel_table_rows"]==0
assert len(a["archival_subpaths"])==8
assert all(x["proof"]["http"]==200 and x["captures"]==[] for x in a["archival_subpaths"].values())
assert all(a["current_live_control_xml"].values())
assert a["group_3"]["cmr_id"]=="G3012780248-ASF"
assert a["group_3"]["first_packet_residual_ms"]==.453
assert a["group_3"]["shape"]==[1410,19726]
assert not a["support"]["dock_proxy_disk_intersects_swansea_conditional_support"]
assert a["timestamp_admitted_ship_points"]==a["complete_scene_labels"]==0
s=json.loads((root/"signal.json").read_bytes())
assert s["prelock_sha256"]==sha256((root/"signal_prelock.json").read_bytes()).hexdigest()
assert s["timing"]["array_rows_half_open"]==[1346,1410]
assert 0 < s["echoes_verified"] < 5_000_000
assert s["processing"]["rd_shape"][0]==64
assert s["processing"]["direct_normalized_error"]<1e-11
assert s["processing"]["parseval_error"]<1e-11
assert all(x["center_after_available_last_packet_s"]>0.4 for x in s["site_diagnostics"])
assert s["independent_scored_ship_labels"]==0
print("verified: bracketed independent Cardiff call, 8 archive paths, native IW3 wet-proxy response, no scored match")
