"""Validate final chronology and measured geometry on the independent Capella expansion."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"ny_bight_oct01_wide_reference"


def resource(p):
    raw=p.read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def verify(test,cause):
    if not test:
        raise ValueError(cause)


coarse,c=resource(HERE/"coarse.json")
geom,g=resource(HERE/"geometry_lock.json")
wave,w=resource(HERE/"blind_expansion.json")
ref,r=resource(HERE/"reference.json")
prior,_=resource(OLD/"measured_support.json")
verify(len(coarse["looks"])==21 and coarse["original_three_windows_verified"] and coarse["geometry_only"] and
       [k for k,v in coarse["looks"].items() if v["cells"]]==["0.5"],"Original geometry replay fails")
verify(geom["protocol_sha256"]==coarse["protocol_sha256"]==digest(HERE/"PROTOCOL.md") and
       geom["expanded_protocol_sha256"]==digest(HERE/"FINE_SCOPE.md") and
       geom["implementation_sha256"]==digest(HERE/"study.py"),"Protocol or source file changed")
verify(geom["coarse_geometry_sha256"]==c and wave["geometry_lock_sha256"]==g and
       geom["original_measured_support_receipt_sha256"]==digest(OLD/"measured_support.json") and
       ref["blind_expansion_sha256"]==w,"Chronology/checksum mismatch")
verify(geom["echo_etag"]==prior["echo_object_etag"] and
       geom["grid_map_cells"]==prior["mapped_water_centers"] and
       not geom["AIS_or_waveform_used_for_selection"] and not wave["AIS_used_before_expansion_lock"],
       "Selection acquired information or geometry changed")
verify(len(geom["all_look_metadata"])==39 and geom["selected_fractions"]==[.5,.465,.535],
       "Fixed PVP sweep or deterministic choice differs")
verify(wave["windows"]["0.5"]["cells"]==prior["unique_three_window_support_cells"]==2376 and
       wave["union_unique_cells"]<=geom["best_conditional_union_cells"] and
       wave["acquired_extra_unique_cells"]==wave["union_unique_cells"]-2376,"Real bounds differ")
verify(all(x["physical_transform"]["checked_fast_direct_rel_error"]<.03 for x in wave["windows"].values()) and
       wave["actual_cphd_response_bytes"]<=7_000_000,"Wave transform or byte cap differs")
verify(ref["independently_reproduced_original_nominal_truth"] and ref["complete_vessel_population_unknown"],
       "Official same-object reference scope differs")
verify(ref["unique_matched_in_short_window"]==ref["unique_moving_matched_in_short_window"]==0 and
       all(v["civil_water"]==0 for v in ref["civil_records_on_supported_water_using_full_aperture_clock"].values()),
       "No-reference finding differs")
verify(ref["official_projection_bytes"]["charged_bytes_against_stage_budget"]==20846141 and
       not ref["official_projection_bytes"]["errors"],"Official source projection did not complete")
print(json.dumps({"coarse":c,"geometry_lock":g,"blind":w,"reference":r},sort_keys=True))
