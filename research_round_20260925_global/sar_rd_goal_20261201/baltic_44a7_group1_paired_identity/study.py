"""Replay the locked blind detector and report paired anonymous AIS identities."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
PAST = HERE.parent/"baltic_44a7_group1_blind_water"
SHIFTS = {"sham_minus_16":-16, "sham_plus_16":16}
RADII = (120,200,240)


def sha(data):
    return sha256(data).hexdigest()


def previous(name):
    return json.loads((PAST/name).read_bytes())


def save(name,data):
    p = HERE/name
    raw = (json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    if p.exists() and p.read_bytes()!=raw:
        raise ValueError(f"Preserve immutable output {name}")
    if not p.exists():
        p.write_bytes(raw)
    return sha(raw)


def quartiles(array):
    samples = np.asarray(array,dtype=float)
    return None if not samples.size else np.quantile(samples,[0,.25,.5,.75,1]).tolist()


def assignment(d,radius):
    good = d<=radius
    i,j = linear_sum_assignment(np.where(good,d,1e9))
    return {int(r):int(c) for r,c in zip(i,j,strict=True) if good[r,c]}


def one_gate_same_place(search,power,original,start_column,shift):
    key = (original[3]+shift)%search["N"], original[4]-start_column
    return search["agrees_with_controls"](power,*key)


def matched_cohort(calls,distance,rows,old_ais,cohort,select):
    select = np.asarray(select,dtype=int)
    results = {}
    for radius in RADII:
        mappings = {}
        for method,matrix in distance.items():
            match = assignment(matrix[select],radius)
            mappings[method] = {int(select[r]):c for r,c in match.items()}
        for method in ("original","matched_gate"):
            previous_count = old_ais["blind_detector_associations"][method][cohort][str(radius)]
            if len(mappings[method])!=previous_count:
                raise ValueError("Previously locked assignment count changed")
        comparison = {}
        base = mappings["original"]
        for method,is_assigned in mappings.items():
            if method == "original":
                continue
            shared = sorted(base.keys() & is_assigned.keys())
            same_key = [r for r in shared if calls["original"][base[r]][1:5]==calls[method][is_assigned[r]][1:5]]
            same_full_alert = sum(calls["original"][base[r]]==calls[method][is_assigned[r]] for r in shared)
            d_shift = [distance[method][r,is_assigned[r]]-distance["original"][r,base[r]] for r in shared]
            comparison[method] = dict(baseline_pair_reference_count=len(base),
                other_pair_reference_count=len(is_assigned), same_reference_intersection=len(shared),
                baseline_only=len(base.keys()-is_assigned.keys()),
                other_only=len(is_assigned.keys()-base.keys()),
                not_associated_by_either=len(select)-len(base.keys()|is_assigned.keys()),
                shared_same_native_peak=len(same_key), shared_same_complete_alarm=same_full_alert,
                signed_grid_center_distance_change_m_quartiles=quartiles(d_shift))
        results[radius] = dict(comparisons=comparison,
            branch_association_grid_distance_m_quartiles={
                method:quartiles([distance[method][r,j] for r,j in match.items()])
                for method,match in mappings.items()
            })
    return results


def after_replay(search,prior,geo,src,archive,native,prod,poly,grid,origin,domain,calls,old_ais):
    found,official,_ = prior["refs"](geo,src,{1:(native,{k:grid[k] for k in domain},origin,poly)},archive)
    rows = found[1]
    if official!=old_ais["sparse_reference_source"]:
        raise ValueError("Same original ordinary official source time prefix or strict cohort changed")
    matrix = {k:np.full((len(rows),len(v)),np.inf,dtype=float) for k,v in calls.items()}
    lags = []
    moving = []
    for i,(_,s,mid,bracket,speed) in enumerate(rows):
        lo,hi,before,after = bracket
        lon,lat = before+(after-before)*(mid-lo)/(hi-lo)
        east,north = search["WGS_LOCAL"].transform(lon,lat)
        lags.append((mid-lo,hi-mid,hi-lo,max(mid-lo,hi-mid)))
        if speed>=prior["SPEED_KNOT"]:
            moving.append(i)
        for branch,alarms in calls.items():
            for j,(_,g,ss,_,_,x,y) in enumerate(alarms):
                if g==1 and s==ss:
                    matrix[branch][i,j] = np.hypot(east-x,north-y)
    summary = dict(zip(("before_center","after_center","bracket_width","furthest_side"),
                       [quartiles(v) for v in np.asarray(lags).T],strict=True))
    return dict(official_AIS_source=official, unique_strict_reference_count=len(rows),
                moving_reference_count=len(moving), all_reference_bracket_seconds_quartiles=summary,
                same_window_all=matched_cohort(calls,matrix,rows,old_ais,"all_reference_matches",range(len(rows))),
                same_window_moving=matched_cohort(calls,matrix,rows,old_ais,"moving_reference_matches",moving),
                underlying_track_identity_or_alarm_coordinate_saved=False,
                absolute_instrument_clock_error_measured=False, formal_confirmation_scored=False)


def run(archive,chart):
    search = runpy.run_path(str(PAST/"study.py"))
    nor = runpy.run_path(str(search["OLD"]))
    prior = runpy.run_path(str(search["EARLIER"]/"study.py"))
    pre,blind = previous("prelock.json"),previous("blind.json")
    lock = save("prelock.json",dict(
        prior_geometry_lock_sha256=sha((PAST/"prelock.json").read_bytes()),
        prior_blind_lock_sha256=sha((PAST/"blind.json").read_bytes()),
        prior_reference_lock_sha256=sha((PAST/"ais.json").read_bytes()),
        unchanged_detector_source_sha256=sha((PAST/"study.py").read_bytes()),
        source_sha256=sha(Path(__file__).read_bytes()),
        protocol_sha256=sha((HERE/"PROTOCOL_ZH.md").read_bytes()),
        wrong_frequency_bin_shifts=SHIFTS, fixed_radius_m=RADII,
        original_echo_object_count=len(blind["measured_Wave_objects"]),
        compressed_echo_byte_bound=blind["compressed_echo_bytes"], pre_echo_and_pre_ais=True,
    ))
    geo,src,native,prod,poly,grid,origin,sizes,cat,cmr = search["admission"](prior,chart)
    support = search["native_support"](geo,native,prod,grid,origin,nor["LOS_SPEED"])
    (x,domain,component,starts,objects),summary = search["stripe"](native,support,sizes)
    fingerprint = search["fingerprint"]
    if (pre["frozen_domain_sha256"]!=fingerprint(sorted((c,v) for c,v in domain.items()))
        or pre["largest_connected_component_sha256"]!=fingerprint(sorted(component))
        or pre["chosen_fast_chunk_columns"]!=list(range(x,x+3))
        or pre["exact_objects"]!=[list(v) for v in sorted((a,b,sizes[a,b]) for a,b in objects)]):
        raise ValueError("Exact prior search stripe or raw inventory changed")
    output = {"original":[], "matched_gate":[]} | {method:[] for method in SHIFTS}
    measured = []
    windows = {}
    with ThreadPoolExecutor(6) as pool:
        jobs = {s:pool.submit(search["read_row"],src,native,s,x,sizes) for s in starts}
        for s,future in jobs.items():
            power,pieces,errors = future.result()
            a,b,info = search["row_values"](nor,x,s,power,domain,native)
            output["original"].extend(a)
            output["matched_gate"].extend(b)
            measured.extend(pieces)
            offset = x*native["block_shape"][1]
            for label,shift in SHIFTS.items():
                output[label].extend(p for p in a if one_gate_same_place(search,power,p,offset,shift))
            windows[s] = dict(info, original_alarms_before_NMS=len(a),range_control_before_NMS=len(b),
                              direct_FFT_error=errors)
    if blind["measured_Wave_objects"]!=[list(v) for v in sorted(measured)] or (
            json.loads(json.dumps(windows))!=blind["stats_per_window"]):
        raise ValueError("Original echo hashes, counts, or per-window checks differ")
    calls = {}
    counts = {}
    for label, proposals in output.items():
        calls[label],counts[label] = nor["dedup"](proposals)
    alarms = fingerprint((calls["original"],calls["matched_gate"]))
    if (alarms!=blind["blind_alarm_sha256"] or counts["original"]!=blind["baseline_original"]
        or counts["matched_gate"]!=blind["with_8dB_matched_range_gate"]):
        raise ValueError("Previously committed exact blind alarm rows or suppression counts changed")
    sh = 16/(64*native["q"]["pri"])
    re = save("blind_replay.json",dict(pre_echo_pre_ais_lock_sha256=lock,
        exact_prior_all_waveforms_reproduced=True, exact_primary_alert_rows_reproduced=True,
        exact_prior_per_window_validation_reproduced=True,
        original_and_gate_alarm_digest=alarms,
        all_compressed_echo_bytes=sum(v[2] for v in measured), original_echo_object_count=len(measured),
        physically_shifted_control_absolute_hz=sh,
        signed_folded_control_shifts=SHIFTS,fixed_coverage_km2=len(domain)*.0625,
        all_branch_alarms=counts, branch_digest_sha256=fingerprint(calls), AIS_not_open_yet=True))
    print("Blind alarm and 39 public object hashes matched exactly. Controls committed",re,
          {k:v["final_blind_alerts"] for k,v in counts.items()},flush=True)
    ais = after_replay(search,prior,geo,src,archive,native,prod,poly,grid,origin,domain,calls,previous("ais.json"))
    done = save("pairing.json",dict(blind_replay_sha256=re,**ais))
    print("Completed official anonymous paired associations",done,flush=True)
    for rad,v in ais["same_window_all"].items():
        print(rad,v["comparisons"],flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("official_ordinary_archive",type=Path)
    parser.add_argument("verified_public_ocean",type=Path)
    args = parser.parse_args()
    run(args.official_ordinary_archive,args.verified_public_ocean)
