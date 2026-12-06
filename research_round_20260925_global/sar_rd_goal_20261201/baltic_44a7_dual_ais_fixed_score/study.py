"""Independently match one dual-receiver civilian reference to fixed native RD alarms."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from pyproj import Geod


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PAST = BASE / "baltic_44a7_group1_blind_water"
SECOND = BASE / "baltic_44a7_group1_second_ais"
REPLAY = BASE / "baltic_44a7_group1_paired_identity" / "study.py"
EARTH = Geod(ellps="WGS84")
NATIVE_RADII = (120,200,240)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write(name, value):
    path = HERE / name
    raw = (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Computed output diverged from preserved {name}")
    if not path.exists():
        path.write_bytes(raw)
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def interp(bounds, mid):
    a,b,lo,hi = bounds
    return lo+(hi-lo)*((mid-a)/(b-a))


def secondary_refs(tracks, geo, search, prior, native, selected, grid, t, bracket):
    position = runpy.run_path(str(BASE/"denmark_measured_center_ais"/"geometry.py"))["track_position"]

    def cell(point):
        return tuple(np.floor(np.asarray(geo.equal_area(*point))/search["STEP"]).astype(int))

    admitted = {}
    for key,messages in tracks.items():
        opportunities = []
        for s in native["starts"]:
            mid = (t[s]+t[s+63])/2
            p,_ = position(messages,mid,30.)
            if p is None:
                continue
            c = cell(p)
            if c not in selected or selected[c][0] != s:
                continue
            ba = bracket(messages,mid)
            endpoints = [position(messages,t[i],30.)[0] for i in (s,s+63)]
            if ba is not None and all(v is not None and cell(v)==c for v in endpoints):
                opportunities.append((grid[c][0],s,mid,ba,c))
        if opportunities:
            _,s,mid,ba,c = min(opportunities,key=lambda p:(p[0],p[1]))
            admitted[key] = (s,mid,ba,c)
    return admitted


def scores(search, prior, geo, src, archive, native, production, poly, grid, origin, domain, calls,
           old_ais, replay, second):
    del production
    assert (HERE/"blind_replay.json").is_file()
    found,official,local = prior["refs"](geo,src,{1:(native,{k:grid[k] for k in domain},origin,poly)},archive)
    reference = official["official_AIS"]
    old = old_ais["sparse_reference_source"]
    invariant = ("source_url","sum_bytes_official_archive","crc32_of_public_csv","used_matching_local_zip")
    if any(reference[k] != old["official_AIS"][k] for k in invariant) or official["stats"][1] != old["stats"]["1"]:
        raise ValueError("Previously fixed public official reference cohort differs")
    tracks, proof = second["public_projection"]()
    t = src.EPOCH.timestamp() + native["t"]
    secondary = secondary_refs(tracks,geo,search,prior,native,domain,grid,t,local["brackets"])
    rows = found[1]
    shared = []
    shifts = []
    widths = []
    for i,(key,start,mid,bound,speed) in enumerate(rows):
        second_row = secondary.get(int(key))
        if second_row is None or second_row[0] != start:
            continue
        start2, mid2, bound2, c2 = second_row
        assert start == start2 and mid == mid2
        point = interp(bound,mid)
        if tuple(np.floor(np.asarray(geo.equal_area(*point))/search["STEP"]).astype(int)) != c2:
            continue
        shared.append(i)
        shifts.append(EARTH.inv(*point,*interp(bound2,mid))[2])
        widths.append([round(mid-bound[0],4),round(bound[1]-mid,4),
                       round(mid-bound2[0],4),round(bound2[1]-mid,4)])
    previous_second = read(SECOND/"receipt.json")["join"]
    if len(rows) != 5 or len(secondary) != previous_second["second_full_aperture_keys"] or (
            len(shared) != previous_second["shared_strict_same_window_keys"]):
        raise ValueError("Dual-receiver reference membership differs from registration")
    if not shared:
        raise ValueError("No positive dual agreement to score")

    branches = {}
    for name,alarms in calls.items():
        matrix = np.full((len(rows),len(alarms)),np.inf)
        for i,(_,s,mid,bound,_) in enumerate(rows):
            e,n = search["WGS_LOCAL"].transform(*interp(bound,mid))
            for j,(_,g,ss,_,_,x,y) in enumerate(alarms):
                if g==1 and ss==s:
                    matrix[i,j] = np.hypot(e-x,n-y)
        distances = {}
        for radius in NATIVE_RADII:
            whole = replay["assignment"](matrix,radius)
            shared_only = replay["assignment"](matrix[shared],radius)
            if name in ("original","matched_gate"):
                expected = old_ais["blind_detector_associations"][name]["all_reference_matches"][str(radius)]
                if len(whole) != expected:
                    raise ValueError("Previously fixed whole-official assignment changed")
            distances[radius] = dict(
                official_all_matches=len(whole), official_all_reference_count=len(rows),
                joint_reference_matches_in_official_assignment=sum(i in whole for i in shared),
                joint_reference_matches_after_assessing_just_joint=len(shared_only),
                joint_same_window_pairs_passing_radius=int((matrix[shared] <= radius).sum()),
                joint_assessment_match_distances_m=sorted(round(float(matrix[shared[i],j]),4)
                                                         for i,j in shared_only.items()))
        branches[name] = dict(alarms=len(alarms), by_radius=distances)
    return dict(
        official_ais=official, second_ais_read_receipt=proof,
        official_strict_count=len(rows), second_strict_count=len(secondary),
        common_same_window_cell_references=len(shared), unshared_secondary_count=len(secondary)-len(shared),
        shared_same_window_offset_m=sorted(shifts), shared_roster_bracket_seconds_official_then_second=widths,
        branches=branches, authoritative_complete_vessel_truth=False, formal_engineering_scored=False,
        identities_positions_or_echoes_saved=False, conditionally_may_share_same_vessel_broadcast=True)


def run(archive, chart):
    replay = runpy.run_path(str(REPLAY))
    second = runpy.run_path(str(SECOND/"check.py"))
    inherited = replay["run"].__globals__
    released = write("protocol_lock.json", dict(
        protocol_sha256=file_hash(HERE/"PROTOCOL_ZH.md"), source_sha256=file_hash(Path(__file__)),
        inherited_scheme_sha256=file_hash(REPLAY),
        second_archived_receipt_sha256=file_hash(SECOND/"receipt.json"),
        previous_detector_receipt_sha256=file_hash(PAST/"blind.json"),
        receiver_data_open_before_lock=False, measured_echo_before_lock=False))

    def output(name, value):
        if name=="prelock.json":
            value = value | {"dual_reference_protocol_sha256":released}
        if name=="pairing.json":
            name="result.json"
        return write(name,value)

    def join(*args):
        return scores(*args,replay,second)

    with patch.dict(inherited,{"save":output,"after_replay":join}):
        try:
            inherited["run"](archive,chart)
        except KeyError as error:
            if error.args != ("same_window_all",) or not (HERE/"result.json").is_file():
                raise
    print(json.dumps(read(HERE/"result.json")["branches"],sort_keys=True),flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("ocean",type=Path)
    args = cli.parse_args()
    run(args.archive,args.ocean)
