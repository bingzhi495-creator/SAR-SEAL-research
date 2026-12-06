"""Check Borneo fixed-site held results without a new waveform read."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(ob):
    data=json.dumps(ob,sort_keys=True,separators=(",",":"),allow_nan=False)
    return sha256(data.encode()).hexdigest()


def main():
    prior=read(HERE.parent/"borneo_disjoint_facility_echo"/"receipt.json")
    lock=read(HERE/"lock.json")
    scores=read(HERE/"results.json")
    assert lock["parent_receipt_fingerprint"]==digest(prior)
    assert scores["lock_fingerprint"]==digest(lock)
    assert lock["pulse_halves"]==[[0,32],[32,64]]
    assert lock["held_search_halfwidth"]==0 and lock["two_wrong_phase_bins"]==[-8,8]
    assert len(lock["windows"])==len(scores["native_held_wave_receipts"])==4
    assert scores["tested_facilities"]==4 and scores["tested_water_positions"]==8
    assert scores["independent_acquisitions"]==1
    assert all(scores[k] is None for k in ("false_alarm_density","precision","recall"))
    assert not scores["stored_target_coordinates_or_raw_iq"]
    bytes_total=0
    chunk_count=0
    for b,w in zip(lock["windows"],scores["native_held_wave_receipts"],strict=True):
        assert (b["group"],b["row"])==(w["group"],w["row"])
        assert w["raw_shape"]==[64,4527] and w["direct_error"]<2e-12
        assert w["objects"] and b["expected_chunks"]=={
            str(a["column"]):[a["bytes"],a["sha256"]] for a in w["objects"]}
        bytes_total+=sum(a["bytes"] for a in w["objects"])
        chunk_count+=len(w["objects"])
    assert bytes_total==lock["compressed_echo_bytes"]==2597936
    assert chunk_count==lock["compressed_echo_object_count"]==12
    assert scores["original_apertures"]["held_facility_over_water_db"]["positive_directions"]==6
    assert scores["disjoint_apertures"]["held_facility_over_water_db"]["positive_directions"]==5
    retain=scores["facility_pairs_positive_in_all_four_held_directions"]
    assert list(sorted(retain.values()))==[1,2,2,2,3]
    assert retain["held_facility_over_water_db"]==2
    assert retain["held_facility_over_two_wrong_phases_db"]==3
    print(json.dumps(dict(verified=True, result_sha256=digest(scores), lock_sha256=digest(lock),
                          echo_bytes=bytes_total, echo_objects=chunk_count),sort_keys=True,indent=2))


if __name__=="__main__":
    main()

