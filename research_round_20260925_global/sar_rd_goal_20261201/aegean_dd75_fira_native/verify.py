"""Verify the saved DD75 geometry and native measurements without opening waveforms."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def convert(value):
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def verify():
    geometry = json.loads((HERE / "geometry.json").read_text(encoding="utf-8"))
    signal = json.loads((HERE / "signal.json").read_text(encoding="utf-8"))
    assert all(signal[key] == value for key, value in geometry.items())
    lock_bytes = (HERE / "prelock.json").read_bytes()
    lock = json.loads(lock_bytes)
    assert geometry["prelock_sha256"] == sha256(lock_bytes).hexdigest()
    assert geometry["actual_metadata_bytes"] <= lock["limits"]["max_total_metadata_bytes"]
    timing = signal["geometry"]
    assert timing["row_interval"][1] - timing["row_interval"][0] == lock["selection"]["pulses"]
    start, end = map(convert, timing["header_utc"])
    first, last = map(convert, timing["planned_window_utc"])
    assert start <= first < last <= end
    zero = convert(timing["site_zero_doppler_utc"])
    assert zero < start and not timing["zero_doppler_inside_stored_interval"]
    assert zero.isoformat() == "2022-10-25T16:15:27.264493+00:00"
    assert min(bounds[0] for bounds in timing["site_nominal_gain_ranges_db"].values()) > -3.55
    assert not signal["prior_random_chunk_overlaps_this_window"]
    science = signal["measurements"]
    assert science["rd_nonzero"] == science["rd_shape"][0] * science["rd_shape"][1] == 166464
    assert spectral_hash_count(science) == len(timing["planned_echo_chunks"]) == 4
    assert sum(proof["bytes"] for proof in science["echo_proofs"]) == signal["actual_echo_bytes"] == 794064
    assert science["direct_relative_error"] < 1e-12 and science["parseval_relative_error"] < 1e-12
    nominal = [row for row in science["fixed_power_checks"]
               if row["point"] == "site" and row["origin_offset_m"] == 0]
    assert len(nominal) == 2 and all(round(row["local_same_frequency_background_db"], 2) == -3.25
                                     for row in nominal)
    assert signal["scoreable_ships"] == signal["scoreable_water_km2"] == 0


def spectral_hash_count(science):
    return len({proof["sha256"] for proof in science["echo_proofs"]})


if __name__ == "__main__":
    verify()
    print("Verified DD75 geometry, separate data blocks, two clocks, and fixed result.")
