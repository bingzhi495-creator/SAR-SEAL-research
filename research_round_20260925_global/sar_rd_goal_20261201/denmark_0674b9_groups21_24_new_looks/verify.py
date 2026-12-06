"""Verify the distinct window geometry, exact ordinary AIS scope and bounded waveform receipts."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def grab(path):
    b=path.read_bytes()
    return json.loads(b),sha256(b).hexdigest()


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


g, gsha=grab(HERE/"geometry_lock.json")
r, rsha=grab(HERE/"reference_lock.json")
m, msha=grab(HERE/"measurement.json")
prior,prior_sha=grab(BASE/"denmark_other_iw2_admission/admission.json")
check(r["geometry_lock_sha256"]==gsha and m["official_reference_plan_sha256"]==rsha and
      g["central_geometry_authority_sha256"]==prior_sha,"Broken evidence sequence")
check(g["protocol_sha256"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest() and
      g["source_sha256"]==sha256((HERE/"study.py").read_bytes()).hexdigest(),"Executable or protocol differs")
check(g["pre_AIS_and_pre_waveform"] and r["waveform_used_before_reference_plan"] is False,
      "Reference or waveform preceded its planned disclosure")
for k,d in g["groups"].items():
    check(d["central_cells"]==int(prior["header_conditioned_beam_areas_km2"][k]["250"]/.0625) and
          d["own_window_counts"]["695"]==d["central_cells"],"Previously sourced central cells differ")
    check(d["all_packet_rows"]==1548 and len(d["own_window_counts"])==16 and
          d["selected_windows_max_pri_error_microseconds"]<=1e6/65536,"Observed packet/angular windows differ")
    check(d["one_window_per_water_cell"]==d["new_conditional_water_km2"]/.0625,"Area count differs")
    anomaly={"21":[],"24":[1059]}[k]
    check(d["whole_group_pair_errors_outside_precision"]==anomaly and
          all(not int(s)<=i<int(s)+63 for s in d["own_window_counts"] for i in anomaly),
          "An outside timestamp interval could have entered one of the fixed apertures")
check(r["official_AIS"]["live_directory_network_bytes"]==133 and r["official_AIS"]["local_complete_csv_crc_verified"],
      "Official recent archive confirmation differs")
check(sum(q["strict_refs"] for q in r["per_group"].values())==
      r["unique_qualified_two_groups"]+r["both_groups_qualified_keys"],"Cross-window identity deduplication differs")
check(r["unique_moving_1kn_keys"]<=r["unique_qualified_two_groups"],"Movement exceeds qualified identity scope")
check(m["actual_compressed_public_rfinject_echo_bytes"]<=8*1024**2 and
      m["actual_object_count"]<=24 and m["same_Denmark_acquisition"],"Echo scope/budget differ")
if m["bounded_8MiB_plan_realized"]:
    check(m["actual_object_count"]==r["waveform_objects"] and
          m["actual_compressed_public_rfinject_echo_bytes"]==r["wave_byte_budget"],"Measured echo scope differs")
for k,v in m["profiles"].items():
    for arm in v["shape_measurements"].values():
        check(0<=arm["joint_pass"]<=arm["valid"]==r["per_group"][k]["strict_refs"],"Reference and wave assignment differ")
print(json.dumps({"geometry":gsha,"references":rsha,"waves":msha},sort_keys=True))
