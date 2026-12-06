"""Verify the public Wales 82C1 audit outputs without re-reading raw data."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(value):
    body = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(body.encode()).hexdigest()


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def verify():
    lock, blind, refs = (load(f) for f in ("lock.json","blind.json","fixed_markers.json"))
    assert blind["lock_sha256"] == digest(lock)
    assert refs["blind_sha256"] == digest(blind)
    assert lock["product"] == blind["product"]
    assert len(lock["metadata_sha256"]) == 6
    for p, expected in lock["gates_sha256"].items():
        assert sha256((HERE.parent/p).read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest() == expected
    assert len(lock["echo_by_object"]) == blind["echo_objects"] == 15
    assert sum(x[0] for x in lock["echo_by_object"].values()) == blind["echo_bytes"] == 2909093
    assert len(lock["windows"]) == len(blind["windows"]) == 3
    geometry = {}
    for scope, n, k in (("range_robust",11361,13),("beam6_+0.00",1382,8),("beam6_all_offsets",367,6)):
        assert lock["union"][scope]["cells"] == n
        assert lock["union"][scope]["km2"] == n/16
        stats = blind["summary"][scope]
        assert stats["OS"] == stats["OS_plus_8dB"]
        rule = stats["OS_plus_8dB"]
        assert rule["union_dedup"]["final_blind_alerts"] == k
        assert rule["per_clock_counts"] == {x:k for x in lock["clocks"]}
        assert rule["alerts_per_km2"] == k/(n/16)
        geometry[scope]={"cells":n,"alerts":k}
    for j,w in zip(lock["windows"],blind["windows"],strict=True):
        assert (j["group"],j["row"]) == (w["group"],w["row"])
        assert j["stop"]-j["start"] == 64
        assert w["shape"][0] == 64
        assert max(w["parseval_relative_error"],w["direct_chirp_relative_error"]) < 1e-11
        assert all(v["confirmed_cells"]==j["domain_counts"]["range_robust"]
                   for v in w["clock_metrics"].values())
    assert len(refs["markers"]) == 4
    assert all(not v["in_any_exact_burst"] and not any(v["in_domain"].values())
               and not any(v["gated_alert_within_240_m"].values()) for v in refs["markers"].values())
    assert all(blind[m] is None for m in ("precision","recall","false_alarm_density"))
    assert not blind["raw_iq_or_rd_retained"]
    return dict(verified=True, checked_scopes=geometry, checked_markers=4,
                lock_sha256=digest(lock), blind_sha256=digest(blind), marker_sha256=digest(refs))


if __name__=="__main__":
    print(json.dumps(verify(),sort_keys=True,indent=2))


