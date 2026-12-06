"""Verify exact geometry/echo/independent-reference accounting."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"sf_dec05_rd_detection"


def read(p):
    payload=p.read_bytes()
    return json.loads(payload),sha256(payload).hexdigest()


def check(predicate,problem):
    if not predicate:
        raise ValueError(problem)


p,p_sha=read(HERE/"geometry_lock.json")
m,m_sha=read(HERE/"measured.json")
r,r_sha=read(HERE/"reference.json")
old,prev=read(OLD/"lock.json")
check(p["protocol_sha256"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest() and
      p["source_sha256"]==sha256((HERE/"study.py").read_bytes()).hexdigest(),"Method source or protocol differs")
check(p["earlier_lock_sha256"]==prev and m["geometry_lock_sha256"]==p_sha and
      r["measured_lock_sha256"]==m_sha,"Broken geometry/echo/reference order")
check(p["echo_etag"]==old["source"]["source_etag"] and
      p["separate_AIS_and_raw_selection"] and m["scope_locked_before_reference"],"Source binding or chronology differs")
check(set(p["look_reports"])=={str(i/10) for i in range(1,10)} and
      set(m["measured_by_look"])=={str(f) for f in p["geometry_only_selected_fractions"]},"Fixed looked geometry changed")
check(1<len(m["measured_by_look"])<=3 and
      m["actual_echo_bytes"]==len(m["measured_by_look"])*64*2048*8,"Echo byte bound differs")
baseline=m["measured_by_look"]["0.5"]
check(baseline["signal_sha256"]==old["source"]["raw_complex_values_sha256"] and
      baseline["grid_cells"]["model_3db"]==p["prospective_primary_model_original_cells"]==2671,
      "Original source or beam scope differs")
new=(2671+m["gain_3db_new_cells"])*24**2/1e6
check(round(new,10)==round(m["actual_primary_3db_area_km2"],10),"Union area or incremental cells differ")
check(r["by_look"]["0.5"]["model_3db"]=={"covered":4,"moving":1} and
      r["by_look"]["0.5"]["model_6db"]=={"covered":5,"moving":2},"Original reference coverage differs")
check(r["actual_precision_recall_and_unknown_background_identities_unavailable"],
      "No complete population denominator was established")
ap,ap_sha=read(HERE/"all_looks_prelock.json")
ar,ar_sha=read(HERE/"all_looks_reference.json")
check(ap["original_geometry_receipt_sha256"]==p_sha and
      ar["metadata_only_reference_prelock_sha256"]==ap_sha and
      ap["official_scope_protocol_sha256"]==sha256((HERE/"ALL_LOOKS_SCOPE.md").read_bytes()).hexdigest() and
      ap["implementation_sha256"]==sha256((HERE/"all_looks.py").read_bytes()).hexdigest(),
      "Nine-look metadata-only lock chain differs")
check(ap["all_original_metadata_masks_replayed"] and ap["newly_requested_cphd_signal_bytes"]==0 and
      ap["primary_upper_union_cells"]>=2671+m["gain_3db_new_cells"] and
      set(ar["by_look"])==set(p["look_reports"]),"Upper bound look ordinals or support differ")
check(all(ar["by_look"][f]==v for f,v in r["by_look"].items()),"Selected actual look count differs from its upper geometry")
print(json.dumps({"scope":p_sha,"wave":m_sha,"reference":r_sha,"all_looks_prelock":ap_sha,"all_looks_reference":ar_sha,
      "area_km2":new,"covered":r["unique_same_supported_aperture"]},sort_keys=True))
