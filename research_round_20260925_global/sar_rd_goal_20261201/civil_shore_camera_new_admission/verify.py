"""Check the stored independent civil camera metadata receipt offline."""
from datetime import datetime
import json
from pathlib import Path
import sys

path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("admission.json")
obj = json.loads(path.read_bytes())
campaign = obj["campaign"]
assert (campaign["parent_products"], campaign["publisher_metadata_objects"]) == (145,16)
assert len(campaign["station_parent_pairs_within_5km"]) == 7
assert all(not rows for rows in campaign["station_parent_pairs_within_5km"].values())

jar = obj["jaroslawiec"]
assert len(jar["parent_intersections_within_5km"]) == 1
assert jar["group18_echo_metadata"]["http"] == 200
assert (jar["group18_shape"], jar["group18_type"]) == ([1548,24072],"complex64")
assert jar["group18_first_packet_utc"] == "2024-10-26T05:08:54.117775+00:00"
assert jar["group18_first_packet_offset_ms"] == .775
burst, = jar["matching_nominal_bursts_within_5km"]
assert burst["cmr_id"] == "G3275917452-ASF" and burst["covers_camera_point"]
assert [datetime.fromisoformat(s.replace("Z", "+00:00")).isoformat() for s in burst["utc"]] == [
    "2024-10-26T05:08:54.117000+00:00", "2024-10-26T05:08:57.240000+00:00",
]

sites = jar["archives"]
assert 9 <= len(sites) <= 14
assert all(x["same_day"]["receipt"]["http"] == 200 and x["same_day"]["hit"]==[] for x in sites.values())
nearest = min(abs(x["nearest"]["hit"]["offset_seconds"]) for x in sites.values() if x["nearest"]["hit"])
assert nearest == 1450076
assert jar["station_water_cells_and_camera_field_of_view_unverified"]
assert all(obj[k]==0 for k in ("admitted_complete_positive_windows","admitted_complete_empty_water_windows",
                              "exposure_confirmed_frames","echo_samples_decoded"))
assert "Signature=" not in path.read_text(encoding="utf-8")
print(f"verified: 145 x 7 spatial screen, IW2 group 18, {len(sites)} archive responses, 0 admitted windows")
