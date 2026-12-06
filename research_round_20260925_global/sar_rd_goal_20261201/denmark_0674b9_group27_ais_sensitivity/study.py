"""Check widened AIS brackets against the exact Denmark group-27 blind alert set."""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from pyproj import Geod
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, box
from shapely.ops import transform as shape_transform, unary_union


HERE = Path(__file__).resolve().parent
BLIND = HERE.parent / "denmark_0674b9_group27_blind_rd"
BLIND_SHA = "6e64b95a2ef6041b71a5e52aab20c3a8f7e958a95f2bf89df17ea73d92d451ab"
AIS_SHA = "acc2748c4e8acad455a17593d4743b2f3bd351eb217fe8cd338a423d5c6008d8"
ANGLES = Geod(ellps="WGS84")
KNOT = .51444444
PRIMARY = (120, 200, 240)
DISTANCES = PRIMARY + (360, 500)
BRACKETS = (30, 120, 180)


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def save(name, value):
    path = HERE / name
    body = encode(value)
    if path.exists() and path.read_bytes()!=body:
        raise ValueError(f"Existing sensitivity receipt differs: {name}")
    if not path.exists():
        path.write_bytes(body)
    return digest(body)


def observed_bracket(track, t, limit):
    stamps = sorted(track)
    i = bisect_left(stamps, t)
    if not 0 < i < len(stamps) or stamps[i]==t:
        return None
    a,b = stamps[i-1:i+1]
    if max(t-a,b-t)>limit or len(track[a])!=1 or len(track[b])!=1:
        return None
    start,=track[a]
    stop,=track[b]
    direction,_,distance = ANGLES.inv(*start,*stop)
    speed = distance/(b-a)
    if max(t-a,b-t)>30 and speed>35*KNOT:
        return None
    return speed,direction


def reference_fill(tracks, position, transform, t, cells, patches, limit, shift, buffered):
    grid, earth = transform["WGS_GRID"],transform["WGS_LOCAL"]
    windows = [(s, t[s]+shift, (t[s]+t[s+63])/2+shift, t[s+63]+shift) for s in cells]
    known = {}
    moving = {}
    for key, track in tracks.items():
        for s, first, mid, last in windows:
            bracket = observed_bracket(track,mid,limit)
            if bracket is None:
                continue
            xyz = [position(track, u, limit)[0] for u in (first,mid,last)]
            if any(point is None for point in xyz):
                continue
            plane = np.asarray([grid.transform(*point) for point in xyz])
            indices = [tuple(p) for p in np.floor(plane/250).astype(int)]
            if buffered:
                valid = all(patches[s].distance(Point(earth.transform(*p))) <= 200 for p in xyz)
            else:
                valid = indices[0]==indices[1]==indices[2] and indices[1] in cells[s]
            if not valid:
                continue
            known.setdefault(key,{})[s] = earth.transform(*xyz[1])
            if bracket[0]>=KNOT:
                moving.setdefault(key,{})[s] = known[key][s]
    return known,moving


def distances(known, alerts, reserved=()):
    vessel = {k for k, _ in reserved}
    alert_index = {i for _, i in reserved}
    keys = [k for k in known if k not in vessel]
    indices = [i for i,_ in enumerate(alerts) if i not in alert_index]
    d = np.full((len(keys),len(indices)),np.inf)
    for k,key in enumerate(keys):
        for j,i in enumerate(indices):
            _,_,s,_,_,x,y = alerts[i]
            p = known[key].get(s)
            if p is not None:
                d[k,j] = np.hypot(x-p[0],y-p[1])
    return d,keys,indices


def assign(matrix, radius):
    d, keys, indices = matrix
    allowed = d <= radius
    i,j = linear_sum_assignment(np.where(allowed,d,1e9))
    pairs = {(keys[k],indices[n]) for k,n in zip(i,j,strict=True) if allowed[k,n]}
    return pairs,int(allowed.sum()),int(np.count_nonzero(allowed.sum(axis=0)>1))


def sensitivity(tracks, position, transform, t, measured, alerts, original):
    patches = {s:shape_transform(transform["TO_LOCAL"].transform, unary_union([box(x*250,y*250,(x+1)*250,(y+1)*250) for x,y in cells]))
               for s,cells in measured.items()}
    baseline,base_moving = reference_fill(tracks,position,transform,t,measured,patches,30,0,False)
    baseline_dist = distances(baseline,alerts)
    baseline_move_dist = distances(base_moving,alerts)
    baseline_result = {r:len(assign(baseline_dist,r)[0]) for r in PRIMARY}
    baseline_motion = {r:len(assign(baseline_move_dist,r)[0]) for r in PRIMARY}
    match_fields = ("match_whole_scope_at_radius_m","moving_matches_at_radius_m")
    if (len(baseline)!=original["all_qualified_reference_identities"] or
            len(base_moving)!=original["moving_at_least_1_kn"] or
            baseline_result!={int(k):v for k,v in original[match_fields[0]].items()} or
            baseline_motion!={int(k):v for k,v in original[match_fields[1]].items()}):
        raise ValueError("Original exact-cell 30 s sparse association did not reproduce")
    reserved,*_ = assign(baseline_dist,240)
    if len(reserved)!=1:
        raise ValueError("Original one matched alert is required")
    rows=[]
    for shift in (0,-120,120):
        for width in BRACKETS if shift==0 else (180,):
            for buffered in (False,True):
                known,moving = reference_fill(tracks,position,transform,t,measured,patches,width,shift,buffered)
                all_d,moving_d = distances(known,alerts),distances(moving,alerts)
                new_d,new_moving_d = distances(known,alerts,reserved),distances(moving,alerts,reserved)
                result={}
                for r in DISTANCES:
                    matched,edges,ambiguous = assign(all_d,r)
                    incremental,*_ = assign(new_d,r)
                    moved,*_ = assign(moving_d,r)
                    added_move,*_ = assign(new_moving_d,r)
                    result[r] = dict(total_matches=len(matched),time_course_moving_matches=len(moved),
                                     in_gate_edges=edges,multi_reference_alerts=ambiguous,
                                     seeded_original_match_plus_new=len(reserved)+len(incremental),
                                     new_pairs_after_reserving_original=len(incremental),
                                     new_moving_pairs_after_reserving_original=len(added_move),
                                     unassociated_ignoring_old_reservation=len(alerts)-len(matched))
                rows.append(dict(per_side_seconds=width, AIS_clock_shift_seconds=shift,
                                 geometry="within_200m_same_window" if buffered else "exact_same_cell",
                                 admitted_unique_reference_count=len(known), moving_reference_count=len(moving),
                                 new_reference_keys_vs_30sec_exact_cell=len(set(known)-set(baseline)),
                                 original_identity_available_same_window=all(
                                     alerts[i][2] in known.get(k,{}) for k,i in reserved),
                                 matching=result))
    return baseline_result,baseline_motion,rows


def execute(chart,archive):
    prior_run = runpy.run_path(str(BLIND/"study.py"))
    original = json.loads((BLIND/"ais.json").read_bytes())
    if digest((BLIND/"blind.json").read_bytes())!=BLIND_SHA or digest((BLIND/"ais.json").read_bytes())!=AIS_SHA:
        raise ValueError("Original published blind/association artifact hash differs")
    scope = save("run_lock.json", dict(
        protocol_sha256=digest((HERE/"PROTOCOL.md").read_bytes()),
        source_sha256=digest(Path(__file__).read_bytes()),
        failed_initial_lock_sha256=digest((HERE/"protocol_lock.json").read_bytes()),
        metadata_protocol_addendum_sha256=digest((HERE/"READ_CMR.md").read_bytes()),
        immutable_original_candidate_sha256=json.loads((BLIND/"blind.json").read_bytes())["immutable_candidate_sha256"],
        immutable_original_blind_receipt_sha256=BLIND_SHA,
        immutable_original_association_receipt_sha256=AIS_SHA,
        predeclared_widths_seconds=BRACKETS,predeclared_radii_m=DISTANCES,
        official_source_not_read_at_lock=True))
    completed = {}
    cmr_proof = {}

    def write_exact(name,value):
        body=encode(value)
        if name=="prelock.json":
            historical=json.loads((BLIND/name).read_bytes())
            past=historical["geometry_metadata"][-1]
            current=value["geometry_metadata"][-1].copy()
            if current["query"]!={"concept_id":"G2918421576-ASF","page_size":1}:
                raise ValueError("Unexpected public ASF CMR concept")
            cmr_proof.update(historical_raw_cmr_response=past,current_raw_cmr_response=current)
            value["geometry_metadata"][-1]["sha256"]=past["sha256"]
            body=encode(value)
            cmr_proof["geometry_prelock_byte_exact_after_cmr_response_sha_only_normalized"]=True
            if current["bytes"]!=past["bytes"] or current["http"]!=200:
                raise ValueError("ASF CMR metadata size or HTTP status has changed")
        if name in ("prelock.json","blind.json"):
            if (BLIND/name).read_bytes()!=body:
                raise ValueError(f"Original replay {name} differed before AIS access")
            completed[name]=digest(body)
            return completed[name]
        if name=="ais.json":
            return save("sensitivity.json",value)
        raise ValueError(f"Unexpected replay file {name}")

    def new_references(prior, transfer, supplied, native, locked, epoch, admitted, alerts):
        if completed.get("blind.json")!=BLIND_SHA:
            raise ValueError("Official AIS may open only after exact original blind replay")
        locked_replay = save("blind_replay.json",dict(
            protocol_lock_sha256=scope,original_blind_receipt_byte_exact=completed["blind.json"],
            original_prelock_sha256=completed["prelock.json"], CMR_transport=cmr_proof,n_alerts=len(alerts),
            exact_native_alert_set_sha256=transfer["array_digest"](alerts),
            access_timing="before official AIS bytes", waveform_blocks=84,waveform_bytes=17870578,
            waveforms_or_alert_coordinates_written=False))
        coast=unary_union([box(x*250,y*250,(x+1)*250,(y+1)*250) for x,y in locked])
        t=native["t"]+epoch
        times={26:(float(t[0]-190),)*2,27:(float((t[0]+t[-1])/2),)*2,28:(float(t[-1]+190),)*2}
        # The original bounded reader retains ±120 s around extrema and stops 180 s past the latest.
        # Fixed 190 s margins therefore include all ±180 s brackets at either ±120 s comparison time.
        tracks,receipt,position=prior["local_ais"](supplied,times,{27:coast},transfer)
        exact,motion,rows=sensitivity(tracks,position,transfer,t,admitted,alerts,original)
        return dict(replay_receipt_sha256=locked_replay,official_ais_archive=receipt,
                    original_exact_join_reproduced=True,all_qualified_reference_identities=3,
                    moving_at_least_1_kn=2,match_whole_scope_at_radius_m=exact,moving_matches_at_radius_m=motion,
                    wider_read_scope_added_up_to_seconds_either_side=310,
                    cases=rows,identity_coordinates_or_alerts_written=False,
                    complete_population_reference=False,actual_false_alarm_rate_scored=False)

    with patch.dict(prior_run["run"].__globals__,write=write_exact,references=new_references):
        prior_run["run"](chart,archive)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ordinary_exact_chart",type=Path)
    ap.add_argument("ordinary_verified_archive",type=Path)
    args=ap.parse_args()
    execute(args.ordinary_exact_chart,args.ordinary_verified_archive)
