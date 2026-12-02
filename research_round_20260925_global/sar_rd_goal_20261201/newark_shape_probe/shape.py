"""Measure CPHD morphology at fixed known vessel centers and aligned water shifts."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SIZE = 5
STEP = 24.
GRID_OFFSETS = np.array([(r,c) for r in range(-2,3) for c in range(-2,3)])
SHIFTS = ((-6,0), (6,0), (0,-6), (0,6))
DAYS = ("23","28")
KEYS = ("rd","phase64","phase256","reverse256","incoherent256")


def read_probe():
    spec = importlib.util.spec_from_file_location("prior_local_probe", PUBLIC/"echo_local_grid_probe/probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


def describe(values, axis):
    assert values.shape == (SIZE,SIZE) and np.all(values>0)
    core = np.max(np.abs(GRID_OFFSETS),axis=1)<=1
    flat = values.ravel()
    baseline = np.median(flat[~core])
    contrast = 10*np.log10(flat[core].mean()/baseline)
    weights = np.maximum(np.log(flat/baseline),0.)
    xy = GRID_OFFSETS[:,::-1]*STEP
    if weights.sum()==0.:
        shape = np.zeros((2,2))
    else:
        delta = xy-np.average(xy,axis=0,weights=weights)
        shape = (delta.T*weights)@delta/weights.sum()
    scale = float(np.trace(shape))
    axis = np.asarray(axis,dtype=float)
    u = axis/np.linalg.norm(axis)
    v = np.array([-u[1],u[0]])
    along = u@shape@u
    across = v@shape@v
    cross = u@shape@v
    gap = float(np.hypot(along-across,2*cross)/scale) if scale>0 else 0.
    signed = float((along-across)/scale) if scale>0 else 0.
    # Independent spectral formula and the 90-degree swapped look direction.
    roots = np.linalg.eigvalsh(shape)
    if scale>0:
        assert np.isclose(gap,(roots[1]-roots[0])/scale,atol=1e-12,rtol=0)
        assert np.isclose(signed,-(v@shape@v-u@shape@u)/scale,atol=1e-12,rtol=0)
    return dict(contrast_db=float(contrast),elongation=gap,spread_m=float(np.sqrt(scale)),
                range_anisotropy=signed,rotated_range_anisotropy=-signed)


def geometry(phase_center,tx,rx,basis):
    a,b=phase_center-tx,phase_center-rx
    absolute=a/np.linalg.norm(a,axis=1,keepdims=True)+b/np.linalg.norm(b,axis=1,keepdims=True)
    projected=absolute.mean(axis=0)@basis[:2].T
    assert np.linalg.norm(projected)>1e-5
    return projected


def anchors(plain,strict,broad):
    x,y,wet,core,_,_=plain
    where=np.column_stack(np.nonzero(core))
    pos=np.column_stack((x[core],y[core]))
    dist,neighbor=cKDTree(pos).query(strict)
    shapes=[]
    adjacent=wet_square=0
    max_seen=0.
    for error,k in zip(dist,neighbor):
        if error>18.:
            continue
        center=where[k]
        max_seen=max(max_seen,float(error))
        adjacent+=1
        shifts=[]
        for n,(dr,dc) in enumerate(((0,0),*SHIFTS)):
            i,j=center+[dr,dc]
            if not (2<=i<wet.shape[0]-2 and 2<=j<wet.shape[1]-2):
                continue
            if not core[i,j] or not wet[i-2:i+3,j-2:j+3].all():
                continue
            if n and np.min(np.hypot(broad[:,0]-x[i,j],broad[:,1]-y[i,j]))<80.:
                continue
            shifts.append((n,np.array([i,j])))
        if shifts and shifts[0][0]==0:
            wet_square+=1
            if len(shifts)>1:
                shapes.append(shifts)
    return shapes, adjacent, wet_square, max_seen


def summarize(known,counterfactual):
    keys=known[0].keys()
    result={}
    for metric in keys:
        t=np.array([p[metric] for p in known])
        c=np.array([np.median([value[metric] for value in items]) for items in counterfactual])
        d=t-c
        pairs=np.array([value[metric]-comparison[metric]
                        for value,items in zip(known,counterfactual) for comparison in items])
        assert len(pairs)==sum(map(len,counterfactual))
        result[metric]=dict(vessel_median=float(np.median(t)),shift_median=float(np.median(c)),
                median_vessel_minus_shift=float(np.median(d)),
                positive_vs_shift_median=int(np.count_nonzero(d>1e-12)),
                tied_vs_shift_median=int(np.count_nonzero(np.abs(d)<=1e-12)),
                vessel_shift_cells_positive=int(np.count_nonzero(pairs>1e-12)),
                vessel_shift_cells_tied=int(np.count_nonzero(np.abs(pairs)<=1e-12)))
    return result


def run_day(day,probe):
    ctx,plain=probe.prior.grid_for_day(day)
    ctx,_,_=probe.route.water_domain(probe.prior,ctx)
    official=probe.prior.source_refs(ctx)
    cutoff=np.column_stack(probe.prior.TO.transform(*official["bracket60"].T))
    extended=np.column_stack(probe.prior.TO.transform(*official["bracket120"].T))
    groups,near,wet,geom_error=anchors(plain,cutoff,extended)
    common=dict(strict_noaa_refs=len(cutoff),adjacent_grid_centers=near,geometrically_wet_vessel_windows=wet,
                maximum_nearest_grid_distance_m=geom_error,geometrically_paired_centers=len(groups))
    if not groups:
        return dict(common,complete_paired_vessels=0,complete_shift_comparisons=0,materialized_cells=0,
                    common_physical_cells=0,axis_rotation_checks=0,independent_phase_value_checks={},metrics={})
    with np.load(probe.prior.BASE/ctx["search"]/"plane_cache.npz",allow_pickle=False) as archive:
        ground,basis=archive["xyz"],archive["basis"]
    groups_cells=[[(j,(center[None,:]+GRID_OFFSETS).astype(int)) for j,center in candidates] for candidates in groups]
    ids=sorted({tuple(v) for candidates in groups_cells for _,cells in candidates for v in cells})
    row,col=np.asarray(ids).T
    positions=ground[row,col]
    spot_lookup={rc:i for i,rc in enumerate(ids)}
    raw,meta,sign=probe.pulses(day)
    powers={"rd":plain[4][row,col]}
    audit={}
    for n in (64,256):
        start=(256-n)//2
        window=slice(start,start+n)
        params={k:v[window] for k,v in meta.items()}
        spec=probe.sample.calculate(sign,raw[window],params)
        mapped,audit[str(n)]=probe.materialize(positions,params,spec,sign)
        powers[f"phase{n}"]=mapped[:,0]
        if n==256:
            powers["reverse256"]=mapped[:,1]
            powers["incoherent256"]=mapped[:,2]
    supported=np.logical_and.reduce([np.isfinite(v)&(v>0) for v in powers.values()])

    by_key={k:([],[]) for k in powers}
    count_first=count_shifts=rotations=0
    for group in groups_cells:
        material=[]
        for role,cells in group:
            take=np.array([spot_lookup[tuple(c)] for c in cells])
            if not supported[take].all():
                continue
            axis=geometry(positions[take[SIZE**2//2]],meta["TxPos"],meta["RcvPos"],basis)
            values={k:describe(z[take].reshape(SIZE,SIZE),axis) for k,z in powers.items()}
            for k,z in powers.items():
                verify=describe(z[take].reshape(SIZE,SIZE),[-axis[1],axis[0]])
                assert np.isclose(verify["elongation"],values[k]["elongation"],atol=1e-12,rtol=0)
                assert np.isclose(verify["range_anisotropy"],values[k]["rotated_range_anisotropy"],atol=1e-12,rtol=0)
                rotations+=1
            material.append((role,values))
        if len(material)<2 or material[0][0]!=0:
            continue
        count_first+=1
        count_shifts+=len(material)-1
        for k,(v,w) in by_key.items():
            v.append(material[0][1][k])
            w.append([view[k] for _,view in material[1:]])
    stats={k:summarize(*by_key[k]) for k in KEYS} if count_first else {}
    return dict(common,complete_paired_vessels=count_first,
                complete_shift_comparisons=count_shifts,materialized_cells=len(ids),
                common_physical_cells=int(supported.sum()),axis_rotation_checks=rotations,
                independent_phase_value_checks=audit,metrics=stats)


def main(days):
    prior=read_probe()
    results={day:run_day(day,prior) for day in days}
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for day,data in results.items():
        print(day,data["complete_paired_vessels"],data["complete_shift_comparisons"],flush=True)
        for k,values in data["metrics"].items():
            print(k,{z:(round(x["median_vessel_minus_shift"],3),x["positive_vs_shift_median"])
                     for z,x in values.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day",choices=DAYS,nargs="*")
    main(cli.parse_args().day or DAYS)
