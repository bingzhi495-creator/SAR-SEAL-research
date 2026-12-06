"""Check immutable inputs, packet boundary, blind scoring and AIS result arithmetic."""
import json
from hashlib import sha256
from pathlib import Path


HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def digest(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def check():
    p=read("prelock.json")
    assert p["source_sha256"]==digest("study.py") and p["protocol_sha256"]==digest("PROTOCOL_ZH.md")
    assert p["exact_existing_detector_sha256"]==digest("../norway_06685c_blind_OS_CFAR/detect.py")
    assert p["existing_fixed_range_gate_sha256"]==digest("../baltic_44a7_group1_blind_water/study.py")
    assert p["no_wave_or_ship_positions_used_before_lock"]
    h=p["packet_clock"]
    assert h["array_shape"]==[656,23726] and h["chunk_shape"]==[41,2966]
    assert h["physical_rows"]==656 and h["modeled_full_rows"]==1409
    assert h["starts"]==[9+82*k for k in range(8)]
    assert 0 <= h["maximum_consecutive_pri_error_s"]<=1/65536
    assert 0 <= h["missing_prefix_clock_residual_s"]<=1e-4
    assert 0<p["planned_echo_bytes"]<=p["cap_bytes"]==36<<20
    assert p["planned_objects"]==sum(p["objects_per_window"].values())
    assert 0<=p["geo_strict_cells"]<=p["geo_measured_cells"]<=p["nominal_wet_cells"]
    assert 0<=p["geo_strict_cells"]<=p["nominal_wet_inset_cells"]
    if not (HERE/"blind.json").is_file():
        print("Plan verified")
        return
    b=read("blind.json")
    assert b["plan_sha256"]==digest("prelock.json")
    assert b["echo_bytes"]==p["planned_echo_bytes"] and b["echo_objects"]==p["planned_objects"]
    assert not b["AIS_loaded"] and not b["individual_alerts_saved"]
    assert b["echo_bytes"]==sum(v["actual_echo_bytes"] for v in b["by_window"].values())
    assert b["echo_objects"]==sum(v["read_objects"] for v in b["by_window"].values())
    assert {w:v["read_objects"] for w,v in b["by_window"].items()}==p["objects_per_window"]
    assert p["geo_measured_cells"]==sum(v["number_full_native_range_cells"] for v in b["by_window"].values())
    assert all(v["score_exact_compact_and_native"] and v["row_break_inside_window"]==32
               and v["prior_distance_check"]<=1e-10 and v["prior_fft_energy_check"]<=1e-12
               for v in b["by_window"].values())
    for scope,arms in b["arms"].items():
        for arm,a in arms.items():
            assert a["before_native_dedup"]==sum(v["pre_dedup"][scope][arm] for v in b["by_window"].values())
            assert a["before_native_dedup"]==(a["identical_native_peak_suppressed"]+a["spatially_suppressed"]+a["final_blind_alerts"])
    if not (HERE/"ais.json").is_file():
        print("Blind verified")
        return
    result=read("ais.json")
    assert result["blind_sha256"]==digest("blind.json")
    for scope,c in result["scopes"].items():
        assert not c["authoritative_complete_vessel_truth"] and not c["formal_work_point_scored"] and not c["references_saved"]
        assert c["source"]["license"]=="CC-BY-4.0"
        assert all(m["crc32_verified"] for m in c["source"]["selected_members"].values())
        for k,cohort in c["cohorts"].items():
            assert cohort["per_group_contacts"]["0"]==cohort["strict_unique"]
            assert 0<=cohort["moving_1kn"]<=cohort["strict_unique"]
            for arm,rads in cohort["arms"].items():
                a=b["arms"][scope][arm]
                last=(0,0)
                for r in ("120","200","240"):
                    x=rads[r]
                    assert last[0]<=x["all_matches"]<=min(a["final_blind_alerts"],cohort["strict_unique"])
                    assert last[1]<=x["moving_matches"]<=min(x["all_matches"],cohort["moving_1kn"])
                    last=(x["all_matches"],x["moving_matches"])
            if scope=="strict":
                assert cohort["strict_unique"]<=result["scopes"]["measured"]["cohorts"][k]["strict_unique"]
    print(json.dumps({n:digest(n) for n in ("prelock.json","blind.json","ais.json")},sort_keys=True))


if __name__=="__main__":
    check()
