"""Recheck fixed blind candidate aggregates before positive-only AIS matching."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
METHOD=runpy.run_path(str(HERE/"study.py"))
D=Transformer.from_crs("EPSG:4326","EPSG:25832",always_xy=True)
RADII=(120,200,240)


def maximum_matches(distances, radius):
    rows, cols=distances.shape
    if not rows or not cols:
        return 0
    edges=distances<=radius
    # A valid assignment always saves more than all other distance costs combined.
    bonus=(rows+1)*(radius+1)
    utility=np.where(edges,bonus-distances,-bonus)
    utility=np.concatenate([utility,np.zeros((rows,rows))],axis=1)
    a,b=linear_sum_assignment(utility,maximize=True)
    return int(np.count_nonzero(utility[a,b]>0))


def match(candidate_rows, refs):
    points=np.asarray([(row.easting_m,row.northing_m) for row in candidate_rows],dtype=np.float64).reshape(-1,2)
    anchors=np.asarray(refs,dtype=np.float64).reshape(-1,2)
    separation=np.linalg.norm(anchors[:,None,:]-points[None,:,:],axis=2)
    paired={str(k):maximum_matches(separation,k) for k in RADII}
    return {"post_nms_alerts":len(points),"matches_by_radius_m":paired,
            "identity_unknown_after_match_by_radius_m":{k:len(points)-n for k,n in paired.items()}}


def apply(blind_receipt, rows, scores):
    locked_bytes=(HERE/"results.json").read_bytes()
    expected = json.loads(locked_bytes)
    comparison = deepcopy(blind_receipt)
    cmr_changed = 0
    # Verified CMR envelopes vary at the HTTP-response level; protect their parsed
    # geometry, fixed URL, lengths and every scoring/packet field.
    actual_cmr = comparison["geometry"]["data"]["cmr"]
    expected_cmr = expected["geometry"]["data"]["cmr"]
    for actual, fixed in zip(actual_cmr, expected_cmr, strict=True):
        if actual["sha256"] != fixed["sha256"]:
            cmr_changed += 1
            actual["sha256"] = fixed["sha256"]
    if comparison != expected:
        raise ValueError("Blind science, geometry or scoring changed. AIS positions have not been reopened.")
    beam, _, previous = METHOD["M"]["verified_receipts"]()
    edges=[datetime.fromisoformat(x) for x in beam["packet_clock"]["packet_group_bounds_utc"]]
    clock=edges[0]+(edges[1]-edges[0])/2
    if len(rows)!=blind_receipt["unique_centres_actually_scored"] or previous["reference_count"]!=3:
        raise ValueError("Unexpected blind output or reference cohort from the locked receipt")
    refs=[]
    def receive(position):
        easting,northing=D.transform(*position(clock))
        covered=sorted(row.grid_id for row in rows
                      if abs(row.easting_m-easting)<=100 and abs(row.northing_m-northing)<=100)
        if covered:
            refs.append((easting,northing))
    
    evidence=METHOD["P"]["REFERENCES"]["apply_to_311802"](receive)
    outputs={}
    for origin,arms in scores.items():
        scans={}
        for label,strict in (("six_controls",False),("six_controls_plus_fixed_8db",True)):
            scans[label]={}
            for arm,data in arms.items():
                candidates=METHOD["suppress"]([(row, score[0]) for row,score in zip(rows,data)
                              if score[0]>0 and (not strict or score[1]>=8.0)])
                scans[label][arm]=match(candidates,refs)
        outputs[origin]=scans
    return {"locked_blind_receipt_sha256":sha256(locked_bytes).hexdigest(),
            "all_previous_ais_references":evidence["unique_references"],
            "references_in_blind_cell_footprints":len(refs),
            "association_clock_utc":clock.isoformat(),"reference_receipt":evidence,
            "cmr_http_response_digest_changes_excluded_from_replay_comparison":cmr_changed,
            "aggregated_positive_only_matches":outputs,
            "full_independently_scored_maritime_area_km2":0,
            "protocol_sha256":sha256((HERE/"ASSOCIATION_PROTOCOL_ZH.md").read_bytes()).hexdigest()}


def main(path):
    summary=[]
    METHOD["run"](lambda blind,rows,scores:summary.append(apply(blind,rows,scores)))
    result,=summary
    body=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    path.write_bytes(body)
    print(json.dumps(result["aggregated_positive_only_matches"]))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"association.json")
    main(parser.parse_args().output)
