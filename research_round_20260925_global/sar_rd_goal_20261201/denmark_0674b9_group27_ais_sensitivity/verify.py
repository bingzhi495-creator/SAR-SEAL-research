"""Verify that the follow-up receipts preserve original blindness and matched counts."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIG=HERE.parent/"denmark_0674b9_group27_blind_rd"


def read(path):
    payload=path.read_bytes()
    return json.loads(payload),sha256(payload).hexdigest()


def check(ok,message):
    if not ok:
        raise ValueError(message)


_,first=read(HERE/"protocol_lock.json")
proof,ps=read(HERE/"run_lock.json")
blind,bs=read(HERE/"blind_replay.json")
result,rs=read(HERE/"sensitivity.json")
orig,origsha=read(ORIG/"blind.json")
old,oldsha=read(ORIG/"ais.json")
_,original_prelock=read(ORIG/"prelock.json")
check(proof["protocol_sha256"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),"Wrong local protocol")
check(proof["source_sha256"]==sha256((HERE/"study.py").read_bytes()).hexdigest(),"Wrong executable")
check(ps==blind["protocol_lock_sha256"] and bs==result["replay_receipt_sha256"],"Broken new links")
check(first==proof["failed_initial_lock_sha256"] and
      proof["metadata_protocol_addendum_sha256"]==sha256((HERE/"READ_CMR.md").read_bytes()).hexdigest(),
      "Broken initial lock or live CMR method link")
cmr=blind["CMR_transport"]
old_cmr,new_cmr=cmr["historical_raw_cmr_response"],cmr["current_raw_cmr_response"]
check(cmr["geometry_prelock_byte_exact_after_cmr_response_sha_only_normalized"] and
      {k:v for k,v in old_cmr.items() if k!="sha256"}=={k:v for k,v in new_cmr.items() if k!="sha256"},
      "More CMR evidence changed than the raw response hash")
check(origsha==proof["immutable_original_blind_receipt_sha256"]==blind["original_blind_receipt_byte_exact"]
      and original_prelock==blind["original_prelock_sha256"],"Broken original blind link")
check(oldsha==proof["immutable_original_association_receipt_sha256"],"Broken original AIS link")
check(orig["immutable_candidate_sha256"]==blind["exact_native_alert_set_sha256"],"Changed alert set")
check(blind["n_alerts"]==orig["dedup"]["final_blind_alerts"]==73 and blind["waveform_blocks"]==
      orig["actual_original_rfinject_echo_objects"]==84 and blind["waveform_bytes"]==
      orig["actual_compressed_echo_bytes"],"Changed echo bounds")
check(result["original_exact_join_reproduced"] and result["match_whole_scope_at_radius_m"]==
      old["match_whole_scope_at_radius_m"] and result["moving_matches_at_radius_m"]==
      old["moving_matches_at_radius_m"],"Strict replay counts differ")
check(result["official_ais_archive"]["live_directory_network_bytes"]==133 and
      result["official_ais_archive"]["local_complete_csv_crc_verified"],"Wrong archive")
expected={(0,width,geo) for width in (30,120,180) for geo in ("exact_same_cell","within_200m_same_window")}
expected|={(shift,180,geo) for shift in (-120,120) for geo in ("exact_same_cell","within_200m_same_window")}
check(len(result["cases"])==10 and
      {(r["AIS_clock_shift_seconds"],r["per_side_seconds"],r["geometry"]) for r in result["cases"]}==expected,
      "Condition grid differs from protocol")
for row in result["cases"]:
    check(set(row["matching"])=={"120","200","240","360","500"},"Distance gates differ")
    last=-1
    for radius in ("120","200","240","360","500"):
        v=row["matching"][radius]
        check(v["seeded_original_match_plus_new"]==1+v["new_pairs_after_reserving_original"] and
              v["unassociated_ignoring_old_reservation"]==73-v["total_matches"] and
              v["in_gate_edges"]>=v["total_matches"]>=last and
              v["new_pairs_after_reserving_original"]>=v["new_moving_pairs_after_reserving_original"],
              "Assignment totals differ")
        last=v["total_matches"]
    print(row["AIS_clock_shift_seconds"],row["per_side_seconds"],row["geometry"],
          row["admitted_unique_reference_count"],row["moving_reference_count"],
          [row["matching"][str(x)]["new_pairs_after_reserving_original"] for x in (120,200,240,360,500)])
check(not result["actual_false_alarm_rate_scored"] and not result["complete_population_reference"],"Scope differs")
print(json.dumps({"protocol":ps,"blind_replay":bs,"sensitivity":rs},sort_keys=True))
