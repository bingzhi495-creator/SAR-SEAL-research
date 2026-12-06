"""Validate raw unchanged blind digests and the morphology accounting."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
ORIG=HERE.parent/"denmark_0674b9_group27_blind_rd"


def read(p):
    raw=p.read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def expect(ok,reason):
    if not ok:
        raise ValueError(reason)


scope,psha=read(HERE/"lock.json")
morph,msha=read(HERE/"morphology.json")
ref,rsha=read(HERE/"reference.json")
blind,bsha=read(ORIG/"blind.json")
old_ref,_=read(ORIG/"ais.json")
pre,presha=read(ORIG/"prelock.json")
expect(scope["protocol_sha256"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest() and
       scope["source_sha256"]==sha256((HERE/"study.py").read_bytes()).hexdigest(),"File hash mismatch")
expect(morph["prelock_sha256"]==psha and ref["morphology_pre_AIS_sha256"]==msha,"Order hash broken")
expect(morph["proof"]["blind.json"]==bsha==scope["original_blind_sha256"] and
       morph["proof"]["prelock.json"]==presha,"Original experiment digest broken")
expect(morph["original_native_candidate_sha256"]==blind["immutable_candidate_sha256"] and
       scope["original_native_candidates_sha256"]==morph["original_native_candidate_sha256"],"Candidate set differs")
expect(morph["echo_blocks"]==blind["actual_original_rfinject_echo_objects"] and
       morph["waveform_bytes"]==blind["actual_compressed_echo_bytes"],"Source waveform counts differ")
expect(morph["conditional_area_km2"]==blind["conditional_search_area_km2"]==147.875,"Area differs")
expect(ref["match_whole_scope_at_radius_m"]==old_ref["match_whole_scope_at_radius_m"] and
       ref["moving_matches_at_radius_m"]==old_ref["moving_matches_at_radius_m"],"Known reference differs")
expect(ref["reference_edges_within_240m"]==1,"Known reference not unique")
expect(sum(x["alerts"] for x in morph["per_window"])==73 and
       sum(x["matched"] for x in morph["per_window"])==morph["paired_alert_shapes"]["n"],"Window counts differ")
expect(morph["fixed_alert_shapes"]["n"]==73 and
       morph["paired_alert_shapes"]["n"]==morph["paired_same_window_near_threshold_shapes"]["n"] and
       morph["unpaired_alerts"]+morph["paired_alert_shapes"]["n"]==73,"Matched count differs")
for p in (morph["fixed_alert_shapes"],morph["paired_alert_shapes"],morph["paired_same_window_near_threshold_shapes"],
          ref["strict_original_link_morphology"]):
    j=p["joint_classes"]
    expect(sum(j.values())==p["n"] and p["same_doppler_strip_both_halves"]==
           j["strip_and_locally_bright"]+j["strip_without_local_twofold"] and
           p["range_local_both_halves"]==j["strip_and_locally_bright"]+j["local_twofold_without_strip"],
           "Morphology classes fail to partition tested sample")
    expect(p["max_half_reconstruction_error"]<1e-9,"Fourier halves do not reconstruct spectrum")
for p in morph["paired_joint_disagreements"].values():
    expect(sum(p.values())==morph["paired_alert_shapes"]["n"],"Pair disagreement accounting differs")

s=runpy.run_path(str(HERE/"study.py"))
rng=np.random.default_rng(2704)
f,r=16,64
baseline=rng.normal(size=(64,129))+1j*rng.normal(size=(64,129))
tone=np.conj(s["FOURIER"][f])
point=baseline.copy()
point[:,r]+=40*tone
stripe=baseline.copy()
stripe[:,np.r_[r,s["BANK"]+r]]+=40*tone[:,None]
point_metric=s["phase_metrics"](point,f,r)
stripe_metric=s["phase_metrics"](stripe,f,r)
expect(point_metric[1]>2 and stripe_metric[0]>2 and stripe_metric[1]<2,
       "Localized tone and distributed tone failed fixed shape fixture")
print(json.dumps({"lock":psha,"morphology":msha,"reference":rsha,"pair_count":morph["paired_alert_shapes"]["n"]},
                 sort_keys=True))
