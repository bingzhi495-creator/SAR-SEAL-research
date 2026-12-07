"""Independently check the public Setubal F2A8 aggregate receipt."""
from datetime import datetime
import json
from pathlib import Path

r = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
clock = lambda t: datetime.fromisoformat(t.removesuffix("Z") + "+00:00" if t.endswith("Z") else t)
bursts = {entry["id"]: entry for entry in r["focused"]["focus"]}
prior, match = bursts["G3028456898-ASF"], bursts["G3028455738-ASF"]
assert not prior["covered_anchors"] and len(match["covered_anchors"]) == 4
cover = r["matching_raw_catalogue"]["parent"]
assert cover["id"] == "G1745785475-ASF" and cover["covered_anchors"] == match["covered_anchors"]
assert clock(cover["clock"][0]) <= clock(match["clock"][0]) <= clock(match["clock"][1]) <= clock(cover["clock"][1])
end = r["earlier_raw"]["parent"]["clock"][1]
assert (clock(match["clock"][0]) - clock(end)).total_seconds() == r["focused_port_burst_minus_earlier_parent_stop_s"] == 1.355707
probe = r["packet_probes"]
assert (clock(probe["prior_33"]["first_time"]) - clock(prior["clock"][0])).total_seconds() == 0.000005
assert probe["prior_36"]["status"] == r["packet_probes"]["vh_0"]["status"] == 404
assert all(probe[f"vv_{group}"]["status"] == 404 for group in (0, 3, 6, 9))
assert r["asf_exact_archive"]["status"] == 307 and r["asf_exact_archive"]["science_bytes"] == 0
echo = r["nearby_group33_native_echo"]
assert echo["group"] == 33 and echo["swath"] == "IW3" and echo["rd_shape"] == [32, 512]
assert echo["bounded_input_bytes"] == 886_694 and echo["native_input_nonzero_samples"] == 95_045
assert max(echo["range_fft_relative_error"], echo["doppler_fft_relative_error"]) < 1.1e-15
assert sum(o["bytes"] for o in [echo["header"], echo["array_metadata"], *echo["echo_chunks"]]) == echo["bounded_input_bytes"]
ports = r["port_movements"]
assert all(ports[key]["rows"] == value for key, value in (("arrival", 35), ("tabelapartidas", 34), ("tabelaemporto", 34)))
assert all(row["status"] == 200 and row["any_target_date_timestamps"] == 0 for row in ports.values())
for key in ("arrival", "tabelapartidas", "tabelaemporto"):
    assert ports[key]["sha256"] == ports[key + "?date=2020-05-16"]["sha256"]
assert ports["arrival"]["sha256"] == ports["arrival?from=2020-05-16&to=2020-05-17"]["sha256"]
noaa = r["noaa_independent_daily_archive"]
assert noaa["bytes"] == 4_607_675 and noaa["archive_rows"] == 160_529 and noaa["nominal_parent_polygon_platform_rows"] == 0
assert r["new_formally_scored_area_km2"] == 0 and not r["scoring_performed"]
print("Verified native near-port control, adjacent port support, port archive boundary, and zero scored area.")
