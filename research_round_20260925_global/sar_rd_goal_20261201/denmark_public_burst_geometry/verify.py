"""Check saved timing/byte receipts without reading images or broadcast records."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from rfinject_timing import GROUPS

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def verify():
    apr = read("timing_20240403.json")
    octa = read("timing_20241026.json")
    oct_direct = read("timing_20241026_public_crosscheck.json")
    inventory = read("echo_inventory.json")
    low = read("october_narrow_route.json")
    for day, timed in (("20240403", apr), ("20241026", octa)):
        native = inventory["days"][day]
        assert tuple(g["index"] for g in timed["groups"]) == GROUPS[day]
        assert tuple(g["index"] for g in native["groups"]) == GROUPS[day]
        for key, observed in native["totals"].items():
            assert observed == sum(g[key] for g in native["groups"])
        for t, c in zip(timed["groups"], native["groups"], strict=True):
            assert t["end_basis"] == "last_measured_packet" and t["swath"] == "IW3"
            first, last = (datetime.fromisoformat(t[k]) for k in ("first_utc", "last_utc"))
            assert (last - first).total_seconds() == t["span_seconds"]
            assert (first + (last - first) / 2).isoformat() == t["midpoint_utc"]
            assert c["echo_shape"][0] == t["pulse_count"] and c["all_chunk_objects"] == 128
            assert c["central_64_full_fast_time_chunk_objects"] == 16
        assert not timed["ais_data_read"] and timed["raw_signal_bytes_read"] == 0
    independent = oct_direct["groups"][0]
    previous = next(g for g in octa["groups"] if g["index"] == independent["index"])
    for f in ("first_utc", "last_utc", "end_basis", "swath", "pulse_count"):
        assert independent[f] == previous[f]
    assert apr["metadata_total_received_bytes"] == sum(g["public_metadata_read_bytes"] for g in apr["groups"])
    assert low["group"] == previous["index"] and low["actual_rd_common_water_area_km2"] is None
    assert low["clean_echo_central_64_full_fast_time_object_count"] == 16
    assert not low["ais_data_read"] and low["raw_signal_bytes_read"] == 0
    names = ("timing_20240403.json", "timing_20241026.json", "timing_20241026_public_crosscheck.json",
             "echo_inventory.json", "october_narrow_route.json")
    return {"validated_groups": 17, "october_independent_utc_fields_exact": True,
            "raw_signal_bytes_read": 0, "ais_data_read": False,
            "artifact_sha256": {n: sha256((HERE / n).read_bytes()).hexdigest() for n in names}}


if __name__ == "__main__":
    (HERE / "verification.json").write_text(json.dumps(verify(), indent=2) + "\n", encoding="utf-8")
