"""Measure known West alarm identity after conditioning on the physical SAR image axes."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / k) for k in ("west_grd_novelty", "west_azimuth_ambiguity",
                                     "west_background_feature_audit")]
from evaluate_coast import audit, EXTRA, pair_up, ROLES, scene_for
from raster import RasterGeometry, ordinary_file, inverse_utm
from raw_diagnostic import RawSampler
from early_reference import utm

GRID_M = 20
OFFSETS = np.array([(i,j) for i in range(-6,7) for j in range(-6,7) if i*i+j*j<=36])
COORD = GRID_M * (OFFSETS[:,1] - 1j*OFFSETS[:,0])
CORE = np.abs(COORD) <= 80.
RING = ~CORE
CAPS = np.array([.25,1.,1.])
LEVELS = [.25,.50]
SUPPORT = .85
MIN_EFFECTIVE = 3.
FLAG = .01


def projected_axis(annotation, site_en, zone):
    ang = RasterGeometry(annotation)
    rc = ang.pixel(inverse_utm(site_en,zone))
    eligible = np.isfinite(rc).all(axis=1)
    out = np.full(len(rc),np.nan+1j*np.nan)
    good = rc[eligible]
    prev,_,_ = ang.evaluate(good - [.5,0.])
    nxt,_,_ = ang.evaluate(good + [.5,0.])
    delta = utm(nxt[:,1],nxt[:,0],zone) - utm(prev[:,1],prev[:,0],zone)
    vectors = delta[:,0]+1j*delta[:,1]
    out[eligible] = vectors/np.abs(vectors)
    return out


def moment(coordinates, field, floor):
    weight = np.maximum(field-floor,0.)
    if weight.sum() <= 1.e-8:
        return np.nan+1j*np.nan
    p = weight/weight.sum()
    if 1/(p@p) < MIN_EFFECTIVE:
        return np.nan+1j*np.nan
    rel = coordinates - p@coordinates
    trace = p@(np.abs(rel)**2)
    return p@(rel**2)/trace if trace > 0. else np.nan+1j*np.nan


def shape_readout(array, calls):
    sampler = RawSampler(array)
    readings = [sampler.read(calls[:,1:].astype(np.int64), OFFSETS, name) for name in ("rd","focused")]
    np.testing.assert_array_equal(readings[0][1],readings[1][1])
    shared = readings[0][1]
    base = (shared[:,CORE].mean(axis=1)>=SUPPORT) & (shared[:,RING].mean(axis=1)>=SUPPORT)
    shape = np.full((len(calls),2,2),np.nan+1j*np.nan)
    contrast = np.full((len(calls),2),np.nan)
    for index in np.flatnonzero(base):
        valid = shared[index]
        core, ring = valid & CORE, valid & RING
        coords = COORD[core]
        for band, (values,_) in enumerate(readings):
            bright = values[index,core]
            background = np.median(values[index,ring])
            strength = np.quantile(bright,.90)-background
            contrast[index,band] = strength
            if strength > 0.:
                for level,fraction in enumerate(LEVELS):
                    shape[index,band,level] = moment(coords,bright,background+fraction*strength)
    return base,shape,contrast


def joint(values):
    rd, focus = values[:,0], values[:,1]
    products = np.column_stack(((rd*focus),rd[:,0]*rd[:,1],focus[:,0]*focus[:,1]))
    return products.min(axis=1)


def compare(shape, unit):
    native = shape * np.conj(unit[:,None,None]**2)
    native_shear = joint(native.imag)
    rotated_shear = joint(native.real)
    full = (shape[:,0] * np.conj(shape[:,1])).real.min(axis=1)
    return np.column_stack((native_shear,rotated_shear,full))


def pair_control(roles,shape,unit,signal,covariate,ready):
    use = ready & np.isin(roles,("tp","explicit_nonship"))
    cov = covariate[use]
    x = shape[use].copy()
    ax = unit[use]
    a,b = pair_up(np.where(roles[use] == "tp",2,1),np.zeros(len(cov)),cov,CAPS).T
    selected = np.r_[a,b]
    swapped = x[selected].copy()
    swapped[:,1] = x[np.r_[b,a],1]
    sham = compare(swapped,ax[selected])[:,0]
    own = signal[use]
    diff = own[a] - own[b]
    sham_diff = sham[:len(a)]-sham[len(a):]
    delta = np.column_stack((diff,sham_diff,diff[:,0]-sham_diff))
    return dict(pairs=len(a), ship_minus_nonship_median=np.median(delta,axis=0).tolist() if len(a) else None,
                ship_larger=(delta>0).sum(axis=0).tolist(), nonship_larger=(delta<0).sum(axis=0).tolist(),
                covariate_absolute_difference_median=np.median(abs(cov[a]-cov[b]),axis=0).tolist() if len(a) else None)


def role_summary(roles, raw_support, has_geometry, signal, select):
    report = {}
    measurable = np.isfinite(signal).all(axis=1)
    for role in ROLES:
        use = select & (roles == role)
        values = signal[use & measurable]
        report[role] = dict(candidates=int(use.sum()), support=int((raw_support & use).sum()),
                           geometry=int((has_geometry & use).sum()), scored=int(len(values)),
                           above_fixed_001=(values>FLAG).sum(axis=0).tolist(),
                           median=np.median(values,axis=0).tolist() if len(values) else None)
    return report


def drop_simulation(calls,scene,signal,ready,roles):
    usable = np.flatnonzero(ready)
    quota = len(usable)//10
    methods = []
    for values in signal.T:
        indices = usable[np.argsort(-values[usable],kind="stable")[:quota]]
        keep = np.ones(len(calls),dtype=bool)
        keep[indices] = False
        result = Counter(m[1] for m in scene.mark(calls[keep]))
        methods.append(dict(removed_by_original_role=dict(Counter(roles[indices])),
                            replay_roles=dict(result), true_ships=result["tp"],
                            exact_extras=sum(result[k] for k in EXTRA), raw_alarm_quota=quota))
    return methods


def run(data,project,archive):
    out = {}
    sources = audit.read(PUBLIC/"west_grd_novelty"/"sources.json")
    strict = audit.read(PUBLIC/"west_seed_consensus"/"calibration_reconstructed.json")
    strict_threshold = strict["models"]["published_accounting"]["mean"]["cal_strict"]["threshold"]
    for day in audit.DAYS:
        p = audit.ordinary(data/"paired_dense_teacher"/f"{day}_calls.npz")
        with np.load(p,allow_pickle=False) as z:
            whole = z["ordinary"]
        selected = whole[whole[:,0] >= audit.ORIG_CUT]
        origin = audit.origin(data,day,whole)
        site = audit.points(selected,origin)
        src = sources[day]
        [owner] = src["groups"][2]
        asset = owner["product"]
        assert asset.split("_")[4].startswith(day)
        xml = ordinary_file(archive/asset/"vh.xml")
        if xml is None:
            raise FileNotFoundError("Expected existing ordinary public current-pass VH annotation")
        axis = projected_axis(xml.read_bytes(),site,src["zone"])
        path = audit.ordinary(data/"dense_later_replay"/day/"cells10.npy")
        array = np.load(path,mmap_mode="r",allow_pickle=False)
        base,shape,contrast = shape_readout(array,selected)
        del array
        score = compare(shape,axis)
        ready = np.isfinite(score).all(axis=1)
        refs = audit.references(project,data,day,origin)["full"]
        scene = scene_for(selected,refs,origin)
        roles = np.empty(len(selected),dtype="U16")
        for _,label,_,i in scene.mark(selected):
            roles[i] = label
        level = selected[:,0]>=strict_threshold
        called = np.ones(len(selected),bool)
        inputs = np.column_stack((selected[:,0],contrast))
        views = {}
        for name, mask in (("recall80",called),("strict",level)):
            views[name] = dict(
                roles=role_summary(roles,base,np.isfinite(axis),score,mask),
                residual_reassign_lower_bound=int((mask & ~ready & np.isin(roles,EXTRA[:2])).sum()),
                pairs=pair_control(roles,shape,axis,score,inputs,ready & mask))
        finite_axis = np.isfinite(axis)
        theta = np.rad2deg(np.angle(axis[finite_axis]))
        out[day] = dict(product=asset, measured_window_centers=len(selected),
                       project_axis_degrees_east_ccw=np.quantile(theta,[.05,.5,.95]).tolist(),
                       views=views, equal_quota_replay=drop_simulation(selected,scene,score,ready,roles))
    for name, target in (("recall80",(136,631)),("strict",(5,4))):
        rows = [entry["views"][name]["roles"] for entry in out.values()]
        assert (sum(r["tp"]["candidates"] for r in rows),
                sum(r[role]["candidates"] for r in rows for role in EXTRA))==target
    return dict(development_only=True,no_training=True,original_high_cut=audit.ORIG_CUT,
                strict_cut=strict_threshold, retained_columns=["actual_shear","rot45_shear","full_shape_agreement"],
                paired_columns=["actual_shear","rot45_shear","full_shape_agreement","matched_focus_swap","actual_minus_swap"],
                days=out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    result=json.dumps(run(a.data,a.project,a.archive),indent=2,allow_nan=False)+"\n"
    target=HERE/"results.json"
    if a.check:
        assert target.read_text(encoding="utf8")==result
    else:
        target.write_text(result,encoding="utf8")

