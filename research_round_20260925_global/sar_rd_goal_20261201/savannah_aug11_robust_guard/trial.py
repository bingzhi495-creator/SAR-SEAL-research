"""Run the fixed original and robust background normalizations on one independent public scene."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import shapely

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
PAST=PUBLIC/"savannah_oct08_capella_pilot"
INTAKE=PUBLIC/"capella_august_cross_port_intake"
sys.path.insert(0,str(PAST))
import pilot

spec=importlib.util.spec_from_file_location("fixed_august_admission",INTAKE/"preflight.py")
preflight=importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)

STEM="CAPELLA_C09_SS_CPHD_HH_20240811011137_20240811011154"
AUG11=(179560991,1452899,1852689,"c103f028")
SCALERS=("mean_sd","median_mad")
RING_INNER=2
RING_OUTER=6

def read(path):
    return json.loads(path.read_bytes())

def robust_grid(power, valid, core, count):
    result=np.full(power.shape,-np.inf)
    rr,cc=np.nonzero(core)
    indices=np.mgrid[-RING_OUTER:RING_OUTER+1,-RING_OUTER:RING_OUTER+1]
    logical=np.max(np.abs(indices),axis=0)>RING_INNER
    offsets=indices[:,logical]
    values=np.full(power.shape,np.nan)
    values[valid]=10*np.log10(power[valid])
    padded=np.pad(values,RING_OUTER,constant_values=np.nan)
    for first in range(0,len(rr),256):
        r=rr[first:first+256]
        c=cc[first:first+256]
        local=padded[(r+RING_OUTER)[:,None]+offsets[0],(c+RING_OUTER)[:,None]+offsets[1]]
        counts=np.isfinite(local).sum(axis=1)
        np.testing.assert_array_equal(counts,count[r,c])
        use=counts>=36
        if not np.any(use):
            continue
        center=np.nanmedian(local[use],axis=1)
        mad=1.4826*np.nanmedian(np.abs(local[use]-center[:,None]),axis=1)
        stable=mad>1e-6
        rl,cl=r[use][stable],c[use][stable]
        result[rl,cl]=(values[rl,cl]-center[stable])/mad[stable]
    return result

def array_hash(array):
    return sha256(np.ascontiguousarray(array,dtype="<f8").tobytes()).hexdigest()

def original_bank(scratch,manifest,case):
    transient=scratch/"mean_stage"
    transient.mkdir()
    (transient/"PROTOCOL_ZH.md").write_bytes((PAST/"PROTOCOL_ZH.md").read_bytes())
    prior=(pilot.HERE,pilot.proposal,pilot.score_grid,pilot.alerts,pilot.subband)
    captured={"base":[],"powers":[]}

    def grid(power,valid,core,counts):
        scored=prior[2](power,valid,core,counts)
        captured["base"].append(scored)
        captured["powers"].append(power)
        captured.update(valid=valid,counts=counts)
        return scored

    def alerts(scored,core,xy):
        captured.update(core=core,xy=xy)
        return prior[3](scored,core,xy)

    def ranges(cfg,offsets,size,etag):
        fingerprint=sha256(np.asarray(offsets,dtype="<i8").tobytes()).hexdigest()
        if (fingerprint,size,etag,len(offsets)) != (case["planned_exact_offsets_sha256"],
                case["object_bytes"],case["etag"],case["exact_range_count"]):
            raise ValueError("Planned August interval identity changed before reading the science range")
        return prior[4](cfg,offsets,size,etag)

    pilot.HERE=transient
    pilot.proposal=lambda: (manifest,case)
    pilot.score_grid=grid
    pilot.alerts=alerts
    pilot.subband=ranges
    try:
        pilot.rank(scratch/"bank")
    finally:
        pilot.HERE,pilot.proposal,pilot.score_grid,pilot.alerts,pilot.subband=prior
    if (transient/"terminal.json").exists():
        pilot.write(HERE/"terminal.json",dict(radar=read(transient/"terminal.json"),AIS_read=False))
        return None
    return captured,read(transient/"blind_lock.json")

def rank_both(captured):
    old=captured["core"]
    base=captured["base"]
    alternative=[robust_grid(power,captured["valid"],old,captured["counts"])
                 for power in captured["powers"]]
    common=old & np.logical_and.reduce([np.isfinite(values) for values in alternative])
    if not np.any(common):
        raise ValueError("There are no cells common to the two normalizations")
    order={}
    for name,grids in zip(SCALERS,(base,alternative),strict=True):
        order[name]={arm:pilot.alerts(g,common,captured["xy"])
                     for arm,g in zip(pilot.ARMS,grids,strict=True)}
    region,area=pilot.domain_geometry(captured["xy"],common)
    return order,region,int(common.sum()),area

def summaries(order):
    return {name:{arm:dict(sha256=array_hash(rows),candidates=len(rows),
                          z4=int((rows[:,0]>=4).sum()),
                          top20_cutoff=float(rows[19,0]) if len(rows)>=20 else None)
                   for arm,rows in ranking.items()} for name,ranking in order.items()}

def associates(roles,region,order):
    project=pilot.capella.Transformer.from_crs(4326,32617,always_xy=True)
    result={}
    for role,refs in roles.items():
        xy=pilot.point_xy(project,refs)
        keep=shapely.covers(region,shapely.points(xy))
        result[role]=dict(water_supported=int(keep.sum()),footprint=len(refs),arms={})
        for scale,ranking in order.items():
            outcome={}
            for arm,rows in ranking.items():
                distance=cdist(xy[keep],rows[:,1:3])
                outcome[arm]={}
                for radius in (50,120,200):
                    hit=np.flatnonzero(np.any(distance<=radius,axis=0))
                    outcome[arm][str(radius)]=dict(top20=pilot.match_count(distance[:,:20],radius),
                         z4=pilot.match_count(distance[:,rows[:,0]>=4],radius),
                         all_peaks=pilot.match_count(distance,radius),first_rank=int(hit[0]+1) if len(hit) else None)
            result[role]["arms"][scale]=outcome
    return result

def verify_synthetic():
    n=2*RING_OUTER+5
    center=n//2
    rng=np.random.default_rng(380)
    values=rng.lognormal(size=(n,n))
    valid=np.ones((n,n),dtype=bool)
    core=np.zeros((n,n),dtype=bool)
    core[center,center]=True
    counts=pilot.ring_sum(valid.astype("i4"))
    k=RING_OUTER
    values[center-k,center-k]=1e10
    old=robust_grid(values,valid,core,counts)[center,center]
    values[center-k,center-k]=1e40
    new=robust_grid(values,valid,core,counts)[center,center]
    assert old==new and np.isfinite(new) and counts[center,center]==144
    print("Fixed-ring synthetic contamination control passed")

def run(scratch):
    if scratch.parent.resolve()!=PUBLIC.parent.resolve():
        raise ValueError("Choose a fresh direct child of the ordinary workspace")
    manifest=INTAKE/"intake.json"
    candidates=read(manifest)["cases"]
    case=next(x for x in candidates if x["stem"]==STEM)
    assert case["coverage"]["distinct_tight_common_water"]==3
    assert case["planned_signal_bytes"]==1048576
    scratch.mkdir(exist_ok=False)
    try:
        values=original_bank(scratch,manifest,case)
        if values is None:
            return
        buffered,earlier=values
        order,region,n,area=rank_both(buffered)
        with np.load(scratch/"bank/rank_bank.npz",allow_pickle=False) as bank:
            assert pilot.digest(scratch/"bank/rank_bank.npz")==earlier["bank_sha256"]
            outline=shapely.from_wkb(bank["outline_wkb"].tobytes())
            if n==earlier["water_cells"]:
                for arm,a in order["mean_sd"].items():
                    np.testing.assert_array_equal(a,bank[arm])
        lock=dict(previous_mean_sd_rank_output=earlier,comparison_area_km2=area/1e6,
                   common_normalization_cells=n,normalization_scale=1.4826,
                   reference_opened_before_lock=False,ring={"inner_side":5,"outer_side":13,"inner_linf":2,"outer_linf":6,"minimum_cells":36},
                   program_sha256=pilot.digest(Path(__file__)),protocol_sha256=pilot.digest(HERE/"PROTOCOL_ZH.md"),
                   intake_sha256=pilot.digest(manifest),rankings=summaries(order))
        pilot.write(HERE/"blind_lock.json",lock)
        print("Six sets frozen before reading independent AIS",n,flush=True)
        frame,receipt=preflight.day_data("2024-08-11",AUG11)
        if frame is None:
            pilot.write(HERE/"score_terminal.json",dict(reference=receipt,blind_lock_sha256=pilot.digest(HERE/"blind_lock.json")))
            return
        assert receipt["day_rows"]==case["AIS"]["day_rows"] and receipt["crc"]==case["AIS"]["crc"]
        roles,notes=pilot.extract_reference(frame,"sog",outline,case["pvp_utc"])
        result=associates(roles,region,order)
        pilot.write(HERE/"score.json",dict(association=result,reference=receipt,reference_rules=notes,
           blind_lock_sha256=pilot.digest(HERE/"blind_lock.json"),predefined_primary="120 m, physical static, Top20",
           full_scene_truth=False,formal_confirmation_scored=False,physical_motion_direction_scored=False))
        print("RESULT",json.dumps(result,allow_nan=False),flush=True)
    finally:
        for f in [scratch/"bank/rank_bank.npz"]+[scratch/"mean_stage"/name for name in
                  ("PROTOCOL_ZH.md","metadata.json","blind_lock.json","terminal.json")]:
            if f.is_file():f.unlink()
        for path in (scratch/"mean_stage",scratch/"bank",scratch):
            if path.is_dir():path.rmdir()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch",type=Path,nargs="?")
    flags=parser.parse_args()
    verify_synthetic()
    if flags.scratch:
        run(flags.scratch)
