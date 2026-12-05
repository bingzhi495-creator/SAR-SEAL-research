"""Strict same-size controls after an external hydrographic center correction of measured IW2 echoes."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
HYDRO = BASE/"denmark_0674b9_oeresund_tide_clock"
SIGNED = BASE/"denmark_0674b9_signed_range_replay"
AXIS = BASE/"denmark_0674b9_fixed_axis_frequency"
ORIGINAL = BASE/"denmark_0674b9_sparse_motion_local_transfer"
SHIFTS = np.array([0,-24,24,-48,48])
SHAPES = dict(local_3x3=(np.arange(-1,2),np.arange(-1,2)),
              range_9=(np.array([0]),np.arange(-4,5)))


def sha(body):
    return sha256(body).hexdigest()


def write(name,data):
    p = HERE/name
    b = (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError("Changed immutable replay artifact")
    if not p.exists():
        p.write_bytes(b)
    return sha(b)


def hydrographic_inputs(prior):
    audit = prior["read"](HYDRO/"audit.json")
    original_hash = sha((ORIGINAL/"prelock.json").read_bytes())
    if audit["prelock_sha256"] != sha((HYDRO/"prelock.json").read_bytes()) or (
            prior["read"](HYDRO/"prelock.json")["fixed_AIS_sha256"] != original_hash):
        raise ValueError("Linked hydrographic receipt, protocol or historical references changed")
    height = audit["native_slant_height_scenarios_m_min_median_max"]
    groups = audit["group_summaries"]
    ranked = sorted(groups,key=lambda g:groups[g]["station_datum_IDW_tide_cm_rounded"])
    if len(ranked)!=2 or audit["dmi"]["observed_values"]!=23 or len(audit["dmi"]["station_ids"])!=4 or (
            not all(groups[g]["both_clock_beam_passing"] for g in ranked)):
        raise ValueError("Independent same-reference hydrographic source does not meet fixed support")
    tif = np.asarray(height["tide_only"])[[0,2]]
    combined = np.asarray(height["marine_plus_IDW_tide"])[[0,2]]
    marine = np.asarray(height["marine_only"])[[0,2]]
    if np.ptp(tif)<=np.ptp(marine) or not np.allclose(np.sort(combined-tif),marine,rtol=0,atol=1e-12):
        raise ValueError("Published tide/height ordering cannot be reconstructed independently of echoes")
    if np.rint(tif*100).astype(int).tolist()!=[groups[g]["station_datum_IDW_tide_cm_rounded"] for g in ranked]:
        raise ValueError("Public rounded group tide estimates do not match altitude ordering")
    return {int(g):float(h) for g,h in zip(ranked,combined)},audit


def reference(grid, bound, epoch):
    a,b,x,y = bound

    def before(t,height=0.):
        xy=x+((np.asarray(t)-(a-epoch))/(b-a))[:,None]*(y-x)
        return grid.xyz(*xy.T,height)

    return before


def surface(axis,rc,geo,info,lag,phase,carrier,dr):
    return axis["os_plane"](axis["demodulate"](rc,lag,phase,info["nominal_r0"],carrier,dr,geo.C))


def comparisons(axis,plane):
    checked={}
    for name,(frequency,lag) in SHAPES.items():
        q=[float(axis["values_in"](plane,frequency,lag+offset).max()) for offset in SHIFTS]
        checked[name]=axis["compare"](q)
    return checked


def actual_summary(prior,observations):
    counts=("meets_fixed_8","exceeds_all_four","joint_pass")
    scales=("central_db","over_strongest_displaced_db")
    out={}
    for name in observations[0]:
        out[name]={}
        for shape in SHAPES:
            all_scores=[x[name][shape] for x in observations]
            out[name][shape]=dict(eligible=len(all_scores)) | {
                k:sum(s[k] for s in all_scores) for k in counts} | {
                k+"_min_median_max":prior["quantile"]([s[k] for s in all_scores]) for k in scales}
    differences={}
    comparator="ellipsoid_center_minus7"
    for name in ("hydrography_fractional","ellipsoid_center_minus10"):
        differences[name]={}
        for shape in SHAPES:
            pairs=[(x[name][shape],x[comparator][shape]) for x in observations]
            differences[name][shape]=dict(gained=sum(a["joint_pass"] and not b["joint_pass"] for a,b in pairs),
                lost=sum(b["joint_pass"] and not a["joint_pass"] for a,b in pairs),
                central_db_delta_min_median_max=prior["quantile"]([a["central_db"]-b["central_db"] for a,b in pairs]),
                strongest_control_db_delta_min_median_max=
                    prior["quantile"]([a["over_strongest_displaced_db"]-b["over_strongest_displaced_db"] for a,b in pairs]))
    return out,differences


def replay(archive):
    axis = runpy.run_path(str(AXIS/"study.py"))
    checks = axis["synthetic"]()
    prior = runpy.run_path(str(ORIGINAL/"study.py"))
    transfer = runpy.run_path(str(prior["TRANSFER"]/"transfer.py"))
    signed = runpy.run_path(str(SIGNED/"study.py"))
    heights,hydro = hydrographic_inputs(prior)
    clock,official,plan,admit = axis["prepare"](prior,transfer,archive)
    grids = prior["supports_and_clock"](transfer)[0]
    lock = write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
        executable_sha256=sha(Path(__file__).read_bytes()),waveform_ordinal_rows=[695,759],
        initial_execution_prelock_sha256=sha((HERE/"initial_prelock.json").read_bytes()),
        first_retry_prelock_sha256=sha((HERE/"first_retry_prelock.json").read_bytes()),
        old_reference_prelock_sha256=sha((ORIGINAL/"prelock.json").read_bytes()),references_admitted=admit,
        hydrographic_receipt_sha256=sha((HYDRO/"audit.json").read_bytes()),
        prior_fixed_axis_receipt_sha256=sha((AXIS/"audit.json").read_bytes()),echo_objects_open_count=0,
        hydrographic_height_source_year=2024,geometry_height_m_range=[min(heights.values()),max(heights.values())],
        count_per_fixed_shape={k:int(len(f)*len(l)) for k,(f,l) in SHAPES.items()},
        displaced_controls=SHIFTS[1:].tolist(),Q_db=8))
    print("External hydrography, eligible references and four exact centers locked before echo.",flush=True)
    nor = runpy.run_path(str(prior["BLIND"]/"detect.py"))
    base = runpy.run_path(str(prior["OLDER"]/"measure.py"))
    dan = runpy.run_path(str(prior["MEASURE"]/"measure_iw2.py"))
    production,windows,sources = transfer["verified_sources"](dan,nor)
    geo = dan["geo"]
    epoch = dan["src"].EPOCH.timestamp()
    dr = geo.C/(2*geo.FS)
    carrier = production["carrier"]
    obs = []
    observed_shift=[]
    checks_by_group={}
    baseline=[]
    for g,key,bound,_ in plan:
        w = windows[g]
        if np.max(abs(w["time"][[0,-1]]+epoch-np.asarray(clock[g])))>1e-6:
            raise ValueError("Original 64 clock changed")
        trajectory = reference(geo,bound,epoch)
        marine = partial(trajectory,height=heights[g])
        possible=[bool(signed["geometry_valid"](geo,w,production,v,grids[g],transfer["WGS_GRID"],
                    bound,slice(None),epoch)) for v in (trajectory,marine)]
        if not all(possible):
            raise ValueError("Reconstructed hydrographic and ellipsoid centers do not share original beam/support")
        info,rc = transfer["normalized_range"](geo,production,w)
        tx = info["tx_time"]
        path_zero = base["path"](production["orbit"],trajectory,tx,0.)
        path_high = base["path"](production["orbit"],trajectory,tx,heights[g])
        observed_shift.append(float(np.median((path_high-path_zero)/dr)))
        checks_by_group[g]=dict(ellipsoid_geometry_supported=possible[0],hydrographic_geometry_supported=possible[1],
            original_FFT_energy_error=info["processing"]["parseval_error"],geometry_and_raw_valid=True,
            waveform_shape=list(rc.shape),original_waveform_hashes=[r["sha256"] for r in sources[g] if r.get("data_class")=="echo"])
        predict = dict(ellipsoid_center_zero=(path_zero,path_zero),
                       ellipsoid_center_minus7=(path_zero-7*dr,path_zero),
                       ellipsoid_center_minus10=(path_zero-10*dr,path_zero),
                       hydrography_fractional=(path_high,path_high))
        all_planes={name:surface(axis,rc,geo,info,lag,phase,carrier,dr) for name,(lag,phase) in predict.items()}
        obs.append({name:comparisons(axis,plane) for name,plane in all_planes.items()})
        baseline.append(axis["scan"](all_planes["ellipsoid_center_zero"],np.array([0]),axis["WIDE"]))
    previous_range = prior["read"](AXIS/"audit.json")["scan_summary"]["range_17_single_frequency"]
    previous_fitted={}
    for field in previous_range:
        if field.endswith("_min_median_max"):
            key=field.removesuffix("_min_median_max")
            previous_fitted[field]=prior["quantile"]([x[key] for x in baseline])
        else:
            previous_fitted[field]=sum(x[field] for x in baseline)
    hist=max(axis["historic_differences"](previous_fitted,previous_range))
    expected=hydro["calibrated_native_range_shifts_samples_min_median_max"]["marine_plus_IDW_tide"]
    if hist>1e-7 or not np.allclose(prior["quantile"](observed_shift),expected,rtol=0,atol=1e-7):
        raise ValueError("New evaluation did not match external geometric prediction or historical old-center reference")
    out,difference=actual_summary(prior,obs)
    files=[r for group in sources.values() for r in group]
    audit=dict(prelock_sha256=lock,official_AIS_archive=official,source_independent_gauges=4,same_Danish_acquisition_count=1,
        supported_same_reference_count=len(obs),geometry_and_waveform_by_group=checks_by_group,
        threshold_db=8,hydrographic_geometry_center_offset_samples=prior["quantile"](observed_shift),
        original_previous_range_17_counts_reproduced=True,old_aggregate_max_diff=hist,
        genuine_original_RF_echo_object_count=sum(r.get("data_class")=="echo" for r in files),
        genuine_original_RF_echo_bytes=sum(r["bytes"] for r in files if r.get("data_class")=="echo"),
        total_public_RF_and_geometry_bytes=sum(r["bytes"] for r in files)+sum(r["bytes"] for r in production["receipts"]),
        grouped_results=out,paired_differences_from_zero_height_minus7=difference,synthetic_control_check=checks,
        exact_vessel_identity_confirmed=False,original_payload_or_AIS_saved=False,complete_population_scored=False)
    write("audit.json",audit)
    print(json.dumps(dict(results=out,pairs=difference),sort_keys=True),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_existing_official_Danish_ais",type=Path)
    replay(parser.parse_args().ordinary_existing_official_Danish_ais)
