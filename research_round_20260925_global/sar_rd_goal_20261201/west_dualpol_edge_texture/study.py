"""Test aligned VV/VH log-ratio edge texture with an exact matched marginal control."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
OFFSETS = np.moveaxis(np.mgrid[-10:11, -10:11], 0, -1).reshape(-1, 2)
RADIUS = 20*np.linalg.norm(OFFSETS, axis=1)
CORE = np.max(abs(OFFSETS), axis=1) <= 1
CHILDREN = np.array([[0,0],[0,1],[1,0],[1,1]])
VIEWS = ("slant_excess", "azimuth_excess", "slant_true_roughness_contrast", "slant_mirror_roughness_contrast",
         "azimuth_true_roughness_contrast", "azimuth_mirror_roughness_contrast")


def module(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def make_edges(offsets):
    position = {tuple(value): i for i,value in enumerate(offsets)}
    pairs = []
    for i,a in enumerate(offsets):
        for step in ((0,1),(1,0)):
            b = a+step
            if tuple(b) in position:
                pairs.append((i,position[tuple(b)]))
    pairs = np.array(pairs)
    numbers = {tuple(edge): i for i,edge in enumerate(pairs)}
    mirror = np.array([numbers[position[tuple(-offsets[j])],position[tuple(-offsets[i])]] for i,j in pairs])
    np.testing.assert_array_equal(mirror[mirror],np.arange(len(mirror)))
    locations = offsets[pairs]
    edge_delta = np.diff(locations,axis=1)[:,0,::-1]*[1,-1]
    radii = 20*np.linalg.norm(locations.mean(axis=1),axis=1)
    return pairs, mirror, edge_delta, radii


EDGES, MIRROR, EDGE_DELTA, EDGE_RADIUS = make_edges(OFFSETS)
ZONES = ((EDGE_RADIUS>=20)&(EDGE_RADIUS<=100), (EDGE_RADIUS>=120)&(EDGE_RADIUS<=200))


def physical_view(data, day, calls, source):
    root = data/"dense_polar_channels"/day
    names = set(source.read(source.ordinary(root/"grid.json"))["files"])
    power_vh = np.load(source.ordinary(data/"dense_later_replay"/day/"cells10.npy"),mmap_mode="r",allow_pickle=False)
    power_vv = np.load(source.ordinary(root/"vv10.npy"),mmap_mode="r",allow_pickle=False)
    if power_vh.shape[:2] != power_vv.shape or power_vh.shape[2] != 3 or any(
            array.dtype != np.int16 for array in (power_vh,power_vv)):
        raise ValueError("Dual-polarization mapping does not have the registered format")
    centers = calls[:,1:].astype(int)
    anchor_tiles = centers//512*512
    maps = np.zeros((len(calls),len(OFFSETS),2))
    supported = np.zeros(maps.shape[:2],bool)
    ntiles = 0
    for coord in np.unique(anchor_tiles,axis=0):
        name = f"{coord[0]}_{coord[1]}.npz"
        if name not in names:
            continue
        ntiles += 1
        with np.load(source.ordinary(root/name),allow_pickle=False) as record:
            domain,origin = record["domain"],record["offset"]
        ids = np.where((anchor_tiles==coord).all(axis=1))[0]
        cells = centers[ids,None,:]+OFFSETS
        local = cells-origin
        inside = ((local>=0)&(local<domain.shape)).all(axis=2)
        u,v = np.where(inside)
        x,y = local[u,v].T
        usable = domain[x,y]
        u,v = u[usable],v[usable]
        pixels = 2*cells[u,v,None]+CHILDREN
        px,py=pixels[...,0],pixels[...,1]
        good_inside = ((pixels>=0)&(pixels<power_vv.shape)).all(axis=(1,2))
        if not good_inside.all():
            raise ValueError("Registered tile exceeded the source mosaic")
        vvh = power_vh[px,py,:2]
        vvv = power_vv[px,py]
        paired = (vvh[:,:,0]>0).all(axis=1) & (vvv>0).all(axis=1)
        raw = np.stack((vvh[paired,:,1].astype(float), vvv[paired].astype(float)-2048),axis=2)
        db = 10*np.log10((10**(raw/10)).mean(axis=1))
        maps[ids[u[paired]],v[paired]] = db
        supported[ids[u[paired]],v[paired]] = True
    return maps,supported,ntiles


def readout(maps,support,direction):
    both = support[:, EDGES].all(axis=2)
    both = both & both[:, MIRROR]
    delta=maps[:,EDGES[:,1]] - maps[:,EDGES[:,0]]
    measured = np.full((len(maps),len(VIEWS)),np.nan)
    observations=np.zeros((len(maps),2),int)
    covariates=np.full((len(maps),4),np.nan)
    oriented=abs(direction@EDGE_DELTA.T)
    orthogonal=abs((direction[:,::-1]*[1,-1])@EDGE_DELTA.T)
    has_core=support[:,CORE].sum(axis=1)>=8
    for i in np.flatnonzero(has_core & np.isfinite(direction).all(axis=1)):
        group = np.vstack((oriented[i]>=np.cos(np.deg2rad(35.)),orthogonal[i]>=np.cos(np.deg2rad(35.))))
        fit_counts=np.zeros((2,2),int)
        absolute=np.zeros((2,2,2))
        values = np.full((2,2,2),np.nan)
        for j,axis in enumerate(group):
            for k,area in enumerate(ZONES):
                take = np.flatnonzero(both[i] & area & axis)
                fit_counts[j,k] = len(take)
                if len(take) < 12:
                    continue
                a,b = delta[i,take].T
                opposite=delta[i,MIRROR[take],0]
                np.testing.assert_array_equal(np.sort(a),np.sort(opposite))
                absolute[j,k]=np.quantile(abs(delta[i,take]),.75,axis=0)
                scale=1+absolute[j,k].sum()
                values[j,k]=np.quantile(np.column_stack((abs(b-a),abs(b-opposite))),.75,axis=0)/scale
        observations[i]=fit_counts.sum(axis=0)
        if not np.isfinite(values).all():
            continue
        near_far = values[:,0,:]-values[:,1,:]
        excess = near_far[:,1]-near_far[:,0]
        measured[i]=np.r_[excess,near_far.ravel()]
        outside=support[i] & (RADIUS>=120) & (RADIUS<=200)
        inside=support[i] & CORE
        covariates[i,:2]=np.quantile(maps[i,inside],.90,axis=0) - np.median(maps[i,outside],axis=0)
        covariates[i,2:]=absolute[:,0,:].mean(axis=0)
    return measured,observations,covariates


def role_pairs(frame, labels, score, prep, swath, shore, mask, caps):
    valid = (labels>=0)&np.isfinite(score).all(axis=1)&np.isfinite(prep).all(axis=1)&mask
    usable=np.flatnonzero(valid)
    _, first=np.unique(labels[usable],return_index=True)
    usable=usable[np.sort(first)]
    tp, ns = (usable[frame.roles[usable]==role] for role in ("tp","explicit_nonship"))
    dist=abs(prep[tp,None]-prep[ns])
    possible=((dist<=caps).all(axis=2)&(swath[tp,None]==swath[ns])&(shore[tp,None]==shore[ns]))
    weight=(dist/caps).sum(axis=2)
    a,b=linear_sum_assignment(np.where(possible,weight,10000.))
    keep=possible[a,b]
    s,n=tp[a[keep]],ns[b[keep]]
    difference=score[n]-score[s]
    return {"eligible_ship":len(tp),"eligible_nonship":len(ns),"pairs":len(n),
            "matched_IW":dict(Counter(str(x) for x in swath[s])),
            "differences_median_nonship_minus_ship":dict(zip(VIEWS,np.median(difference,axis=0).tolist())) if len(n) else None,
            "nonship_larger":dict(zip(VIEWS,(difference>1e-10).sum(axis=0).tolist())),
            "ship_larger":dict(zip(VIEWS,(difference<-1e-10).sum(axis=0).tolist())),
            "observed_covariate_abs_difference_median":np.median(abs(prep[n]-prep[s]),axis=0).tolist() if len(n) else None}


def summarize(frame, values, mask):
    good=np.isfinite(values).all(axis=1)
    counts={}
    for role in np.unique(frame.roles):
        available=mask&(frame.roles==role)
        rows=values[available&good]
        counts[role]={"original":int(available.sum()),"measured":len(rows),
                      "median":dict(zip(VIEWS,np.median(rows,axis=0).tolist())) if len(rows) else None,
                      "ge_point1":dict(zip(VIEWS,(rows>=.1).sum(axis=0).tolist())),
                      "le_minus_point1":dict(zip(VIEWS,(rows<=-.1).sum(axis=0).tolist()))}
    return counts


def run(data,project):
    sys.path[:0] = [str(project/k) for k in ("tools_local","power_rd_projection","")] + [
        str(PUBLIC/name) for name in ("west_recurring_nonship_removal","west_grd_novelty")]
    import removal

    prior=module("west_signed_range_dark_pair/study.py")
    source=removal.recurrence.archive
    current, locks=removal.original_inputs(data,project)
    days={}
    for day,frame in current.items():
        axis,angle,swath,receipts=prior.candidates_for_geometry(frame,project,day,source)
        maps,support,tiles=physical_view(data,day,frame.candidates,source)
        vals,nedges,rough=readout(maps,support,axis)
        path=source.ordinary(data/"coastal_working_point"/f"{day}_full_supported.npz")
        with np.load(path,allow_pickle=False) as bank:
            n=len(frame.candidates)
            np.testing.assert_array_equal(frame.candidates[:,0], bank["score"][:n])
            np.testing.assert_array_equal(frame.candidates[:,1:], bank["coordinates"][:n])
            shore=bank["band"][:n]
        covariates=np.column_stack((frame.candidates[:,0],rough[:,:2],angle,nedges,rough[:,2:]))
        ref=prior.compatible_references(frame,source)
        marks={"high":np.ones(len(maps),bool),"strict":frame.candidates[:,0]>=locks["cal_strict"]}
        days[day]={k:{"coverage_by_role":summarize(frame,vals,mask),
                     "matches":role_pairs(frame,ref,vals,covariates,swath,shore,mask,np.array([.25,3,3,1,16,40,3,3])),
                     "matches_wide":role_pairs(frame,ref,vals,covariates,swath,shore,mask,np.array([.5,6,6,2,32,80,6,6]))}
                   for k,mask in marks.items()}
        days[day]["public_annotation_sha256"]=receipts
        days[day]["ordinary_source_tiles"]=tiles
    totals=Counter()
    for day in days.values():
        totals.update({x:y["original"] for x,y in day["high"]["coverage_by_role"].items()})
    if (totals["tp"],totals["explicit_nonship"],totals["unmatched"],sum(totals.values()))!=(136,210,420,788):
        raise ValueError("Original high rows or approved role scope do not reproduce")
    return {"days":days,"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "cutoffs":locks,"high_roles_reproduced":dict(totals),"trials_trained":0,"waveform_or_network_reads":False,
            "formal_confirmation_scored":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(args.data,args.project),indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if args.verify:
        if path.read_bytes()!=payload:
            raise ValueError("Independent replay differs")
        (HERE/"verification.json").write_text(json.dumps({"byte_identical_independent_replay":True,
            "results_sha256":sha256(payload).hexdigest(),"script_sha256":sha256(Path(__file__).read_bytes()).hexdigest()},
            indent=2)+"\n",encoding="utf8")
    else:
        path.write_bytes(payload)


if __name__=="__main__":
    main()
