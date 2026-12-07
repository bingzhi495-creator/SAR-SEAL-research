"""Verify that the public Iffezheim receipt covers the preregistered nominal chamber and control cells."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "iffezheim_rhine_closed_reach_native"
GEOMETRY = HERE.parent / "iffezheim_lock_geolocation"


def verify():
    out = json.loads((HERE / "receipt.json").read_bytes())
    prior = json.loads((PARENT / "native_echo.json").read_bytes())
    geom = json.loads((GEOMETRY / "geometry.json").read_bytes())["radar"]
    assert out["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert out["formal_scored_water_km2"] == out["same_time_vessel_truth"] == out["training_updates"] == 0
    assert out["raw_files_written"] == 0
    for k, measurements in out["radar"].items():
        assert measurements["status"] == "complete" and measurements["new_rd_shape"] == [32,512]
        left,right = measurements["new_distance_output"]
        assert (right-left+1)==512
        assert measurements["packet_utc"]==prior[k]["first_last_packet_utc"]
        assert measurements["old_distance_output"]==geom[k]["old_distance_columns"]
        raw = measurements["raw_support"]
        assert raw == [left,right+prior[k]["chirp_samples"]-1]
        assert max(measurements["range_direct_relative_error"],measurements["doppler_direct_relative_error"]) < 2e-12
        consumed = sum(e["bytes"] for e in measurements["echo"])
        assert consumed + prior[k]["header"]["bytes"] + prior[k]["array_metadata"]["bytes"] == measurements["read_total_bytes"]
        width = measurements["range_chunk_width"]
        assert [int(e["source"].rsplit("/",1)[-1]) for e in measurements["echo"]] == list(range(raw[0]//width,raw[1]//width+1))
        for name in ("east","west","union"):
            regions = measurements["measurements"][name]
            core = regions["nominal"]
            for shift,label in ((8,"quarter_prf"),(16,"half_prf")):
                shifted = regions[label]
                assert sorted((i+16+shift)%32-16 for i in core["fft_centered_bin_offsets"])==shifted["fft_centered_bin_offsets"]
                assert core["cells"]==shifted["cells"]
                assert core["range_columns"]==shifted["range_columns"]
        targets = measurements["measurements"]
        assert targets["east"]["nominal"]["range_columns"] + targets["west"]["nominal"]["range_columns"]-measurements["shared_range_columns"] == targets["union"]["nominal"]["range_columns"]
    return sum(m["read_total_bytes"] for m in out["radar"].values())


if __name__ == "__main__":
    print("Verified fixed chamber support, exact pulse timing and equal-size wrong-frequency controls", verify())
