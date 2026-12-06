"""Verify the fixed berth receipts and optionally compare a fresh anonymous replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
INHERITED = HERE.parent/"wales_82c1_wavenet_native_control"/"verify.py"
LIB = runpy.run_path(str(INHERITED))
blob,need = LIB["blob"],LIB["need"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",nargs=2,type=Path)
    a=p.parse_args()
    lock, lock_sha=blob(HERE/"prelock.json")
    geometry, geo_sha=blob(HERE/"geometry.json")
    signal, sig_sha=blob(HERE/"signal.json")
    counts=LIB["check"](geometry,signal,lock,lock_sha)
    need(geometry["civil_vessel_visit"]["actual_historic_port_call_attested"]==1
         and geometry["civil_vessel_visit"]["vessel_time_at_radar"]==0,
         "The port-call and pointwise reference scopes differ")
    need(geometry["geometry"]["quay"]["group"]==32 and geometry["geometry"]["quay"]["cmr"]==lock["asf_focused_concept"],
         "Wrong group or official precise-burst identity")
    need(min(geometry["geometry"]["quay"]["wet_sample_distances_to_boundary_m"])>20,
         "Recorded point is too close to the fixed basin edge")
    data=dict(prelock_sha256=lock_sha,geometry_sha256=geo_sha,signal_sha256=sig_sha,
              code_sha256={k:sha256((HERE/k).read_bytes()).hexdigest() for k in ("study.py","verify.py")},
              echo_bytes=signal["actual_echo_bytes"],verified_echo_objects=counts)
    target=HERE/"verification.json"
    if a.replay:
        replay_geometry, replay_geo_sha=blob(a.replay[0])
        replay_signal, replay_sig_sha=blob(a.replay[1])
        identical_geo={k:v for k,v in geometry.items() if k!="metadata_receipts"}=={
            k:v for k,v in replay_geometry.items() if k!="metadata_receipts"}
        identical_signal={k:v for k,v in signal.items() if k!="metadata_receipts"}=={
            k:v for k,v in replay_signal.items() if k!="metadata_receipts"}
        need(identical_geo and identical_signal and {k:replay_signal[k] for k in replay_geometry}==replay_geometry,
             "Scientific output or immutable echo data changed")
        dynamic=[]
        for old, new in zip(geometry["metadata_receipts"],replay_geometry["metadata_receipts"],strict=True):
            if old==new:
                continue
            need(old["url"]==new["url"] and old["http"]==new["http"]==200,"Different source objects")
            if old.get("scientific_fields_sha256"):
                need(old["scientific_fields_sha256"]==new.get("scientific_fields_sha256"),"Changed CMR identity or geometry")
            else:
                need(old["url"].startswith("https://api.openstreetmap.org/api/0.6/way/"),"Unexpected dynamic scientific object")
            dynamic.append(dict(url=old["url"],query=old.get("query"),scientific_fields_sha256=old.get("scientific_fields_sha256"),
                                raw_response_sha256=[old["sha256"],new["sha256"]]))
        data["replay"]=dict(all_scientific_values_and_echo_hashes_equal=True,fresh_geo_sha256=replay_geo_sha,
                            fresh_signal_sha256=replay_sig_sha,dynamic_responses=dynamic)
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8",newline="\n")
    else:
        stored,_=blob(target)
        need(all(stored[k]==v for k,v in data.items()) and stored["replay"]["all_scientific_values_and_echo_hashes_equal"],
             "Recorded release does not agree with the independent replay")
    print(json.dumps(data,ensure_ascii=False))


if __name__=="__main__":
    main()
