"""Reproduce the label-blind partial Sentinel-1 IW3 native scan and anonymous join."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REFERENCE = BASE / "baltic_5996_fixed_foundation_echo" / "measure_fixed.py"
previous = runpy.run_path(str(REFERENCE))
model = previous["model"]
src = previous["src"]
GROUP = 31
PULSE_BLOCKS = tuple(range(6, 10))
RANGE_BLOCKS = range(8)
DY, WIDTH = previous["DY"], previous["WIDTH"]
N = model.SLOW
Y0 = PULSE_BLOCKS[0] * DY
Y1 = (PULSE_BLOCKS[-1] + 1) * DY
LIMIT_DB = 10.
TOP = 12


def sha(bytes_):
    return sha256(bytes_).hexdigest()


def write(name, data):
    with (HERE / name).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def largest_component(cells):
    todo = set(cells)
    groups = []
    while todo:
        seed = min(todo)
        queue = [seed]
        todo.remove(seed)
        for x, y in queue:
            for nxt in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                if nxt in todo:
                    todo.remove(nxt)
                    queue.append(nxt)
        groups.append(tuple(sorted(queue)))
    return min(groups, key=lambda g:(-len(g), g[0])), len(groups)


def select(attrs, headers):
    h, tag, address, _ = headers
    shape, _ = attrs["catalog"]
    orbit, times, quat, carrier, gain, ins, _, _ = attrs["production"]
    sea, mapping, _ = attrs["chart"]
    geoid, _ = attrs["geoid"]
    orientation, _ = attrs["eop"]
    assert abs(tag[0] - shape[GROUP][1]["sensing"]) < 2e-5
    coverage, masks = model.calculate(
        GROUP, h, tag, address, shape[GROUP], (orbit, times, quat, carrier), orientation,
        (sea, mapping), geoid, ins["iw3_azimuth_steering_rate_deg_per_second"], 0., gain, 17218)
    cell = np.array(sorted(masks["code_6_shared"]))
    corner = cell[:, None, :] * src.SCALE + src.SCALE * np.array(((0,0),(0,1),(1,0),(1,1)))
    lon, lat = src.GEO.inverse(corner[...,0], corner[...,1])
    height = model.altitude(geoid, lon, lat)
    xyz = src.GEO.xyz(lon.mean(1), lat.mean(1), height.mean(1))
    body, _ = model.OLD["frames"](orbit, tag[src.TARGET_ROWS], (times, quat), orientation)
    primary = tag - h["rank"] * h["pri"]
    axes, *_ = model.OLD["bracketed_axes"](body, primary)
    command = (address - model.ADDR_ZERO) * model.ANGLE_PER_ADDR
    start, _ = model.geometrical_starts(orbit, xyz, primary, axes, command)
    fit = (start >= Y0) & (start + N <= Y1)
    group_cells, count = largest_component(map(tuple, cell[fit]))
    inside = set(group_cells)
    ids = np.array([i for i, xy in enumerate(cell) if tuple(xy) in inside])
    assert len(ids) == len(inside) and np.all(fit[ids]) and len(ids) > 30
    locs = (cell[ids] + .5) * src.SCALE
    tree = cKDTree(locs)
    neighbors = []
    for point, near in zip(locs, tree.query_ball_point(locs, 3000), strict=True):
        near = np.asarray(near)
        neighbors.append(near[np.linalg.norm(locs[near] - point, axis=1) >= 1000])
    eligible = np.array([len(x) >= 12 for x in neighbors])
    assert np.count_nonzero(eligible) >= 12
    chosen = [(y,x) for y in PULSE_BLOCKS for x in RANGE_BLOCKS]
    lock = {"protocol_sha256":sha((HERE / "PROTOCOL.md").read_bytes()),"code_sha256":sha(Path(__file__).read_bytes()),
            "group":GROUP, "catalog_concept":shape[GROUP][1]["concept"],
            "pulse_bounds_half_open":[Y0,Y1],"possible_native_objects":len(chosen),
            "science_read_byte_cap":430000*len(chosen), "full_group_address_clock_eligible_cells":len(cell),
            "cells_fit_pulse_support":int(fit.sum()),"connected_components":count,
            "location_count_in_largest_component":len(inside),"area_km2":len(inside)*.25,
            "cells_eligible_for_local_score":int(eligible.sum()),"eligible_score_km2":float(eligible.sum()*.25),
            "alt_focused_clock_shared_gate_intersection":len(inside & masks["focused_6_shared"]),
            "alt_focused_clock_nominal_gate_intersection":len(inside & masks["focused_6"]),
            "range_limits_m":coverage["guard_range_limits_m"],
            "cell_plan_sha256":sha(np.column_stack((cell[ids], start[ids], eligible)).astype("<i8").tobytes()),
            "group_public_footprint_time_utc":[src.SOURCE.iso(tag[Y0]),src.SOURCE.iso(tag[Y1-1])],
            "reference_loaded":False}
    return (cell[ids], locs, xyz[ids], start[ids], neighbors, eligible, chosen, lock)


def convert(waves, chosen, h):
    iq = np.vstack([np.hstack([waves[(y,x)] for x in RANGE_BLOCKS]) for y in PULSE_BLOCKS])
    assert iq.shape == (Y1-Y0,WIDTH) and len(waves) == len(chosen)
    width = round(model.FS*h["tx_pulse_length"])
    t = np.arange(width)/model.FS
    chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(width)
    rc = fftconvolve(iq, chirp.astype(np.complex64)[::-1].conj()[None,:], mode="valid", axes=1)
    samples = [(i,j) for i in (0,len(iq)//2,len(iq)-1) for j in (0,rc.shape[1]//2,rc.shape[1]-1)]
    error = max(abs(rc[i,j]-np.vdot(chirp,iq[i,j:j+width]))/np.max(abs(rc[i])) for i,j in samples)
    assert rc.shape == (len(iq),17218) and np.isfinite(rc).all() and error < 1e-5
    return rc, {"complex_range_shape":list(rc.shape),"direct_complex_checks":len(samples),
                "max_relative_direct_delta":float(error)}


def scan(data, attrs, headers, rc):
    _, _, xyz, starts, neighbors, eligible, _, _ = data
    h, tag, _, _ = headers
    orbit, _, _, carrier, *_ = attrs["production"]
    pulse = starts[:, None] + np.arange(N)
    clock = tag[pulse] - h["rank"] * h["pri"]
    sample_m = src.C/(2*model.FS)
    origin = src.C/2*(h["rank"]*h["pri"]+h["swst"])
    shifts = np.arange(-1,2)
    bank = np.hanning(N)[:,None] * np.exp(-2j*np.pi*np.arange(N)[:,None]*np.arange(-2,3)[None,:]/N)
    watts = []
    for tx in (clock, clock - h["swst"]):
        first = np.linalg.norm(xyz[:,None,:]-orbit(tx), axis=-1)
        rx = tx+2*first/src.C
        for _ in range(4):
            rho = (first+np.linalg.norm(xyz[:,None,:]-orbit(rx), axis=-1))/2
            nxt = tx+2*rho/src.C
            residual = np.max(abs(nxt-rx))
            rx = nxt
        assert residual < 2e-13
        lag = np.rint((rho-origin)/sample_m).astype(int)[...,None] + shifts
        assert lag.min() >= 0 and lag.max() < rc.shape[1]
        value = rc[(pulse-Y0)[...,None],lag]
        phase = np.exp(4j*np.pi*carrier/src.C*(rho-rho.mean(axis=1,keepdims=True)))
        response = np.einsum("npa,np,pd->nad",value,phase,bank)
        power = (abs(response)**2).max(axis=(1,2))
        assert np.isfinite(power).all() and np.all(power>0)
        watts.append(power)
    db = np.full((2,len(xyz)), -np.inf)
    for i in np.flatnonzero(eligible):
        near = neighbors[i]
        for arm, watts_arm in enumerate(watts):
            db[arm,i] = 10 * np.log10(watts_arm[i]/np.median(watts_arm[near]))
    return db


def suppress(score, xy):
    keep = []
    for index in np.argsort(-score, kind="stable"):
        if not np.isfinite(score[index]):
            break
        if not keep or np.all(np.linalg.norm(xy[keep] - xy[index],axis=1) > 1000):
            keep.append(index)
    return np.array(keep)


def match(x, y, tolerance):
    if not len(x) or not len(y):
        return 0
    distance = cdist(x,y)
    admitted = csr_matrix(distance <= tolerance)
    return int(np.count_nonzero(maximum_bipartite_matching(admitted,perm_type="column") >= 0))


def after_lock(cell, xy, eligible, lists, db, agreement):
    primary = previous["PRIMARY"]
    name = "in_force_2025_07_24"
    _, positions, ref = primary["notice"]((name, primary["NOTICES"][name]))
    sites = np.array([src.GEO.equal_area(p.x,p.y) for p in positions])
    cc = np.floor(sites/src.SCALE).astype(int)
    covered = set(map(tuple,cell[eligible]))
    supported = np.array([tuple(q) in covered for q in cc])
    fixed = sites[supported]
    geometry = {"candidate_grid_alarm_counts":agreement,"regulation_receipt":ref,"all_dated_foundations":len(sites),
                "independently_dated_foundations_inside_score_scope":int(supported.sum())}
    for arm, pick in enumerate(lists):
        a = pick[db[arm,pick] >= LIMIT_DB]
        top = pick[:TOP]
        geometry[str(arm)] = {k:{str(t):match(xy[values],fixed,t) for t in (500,1000)}
                              for k,values in (("threshold_10db",a),("top12",top))}
    ferry = BASE / "baltic_5996_cmems_ferrybox" / "receipt.json"
    catalogued = json.loads(ferry.read_text(encoding="utf-8"))
    geometry["known_ferrybox_receipt_sha256"] = sha(ferry.read_bytes())
    geometry["matched_complete_ship_truth"] = None
    geometry["ferrybox_receipt_groups_present"] = len(catalogued.get("groups",{}))
    return geometry


def main():
    fns = {"production":src.production,"catalog":src.catalog,"chart":src.chart,"geoid":src.geoid,"eop":src.earth_orientation}
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = {name:pool.submit(f) for name,f in fns.items()}
        head = pool.submit(src.packets,GROUP)
        attrs = {name:f.result() for name,f in pending.items()}
        headers = head.result()
    data = select(attrs,headers)
    cell, xy, _, _, _, eligible, chosen, lock = data
    write("prelock.json",lock)
    print("Wave prelock",lock["location_count_in_largest_component"],lock["area_km2"],len(chosen),flush=True)
    with ThreadPoolExecutor(max_workers=7) as pool:
        raw = list(pool.map(previous["fetch"],chosen))
    rc, numeric = convert({item:wave for item,wave,r in raw},chosen,headers[0])
    db = scan(data,attrs,headers,rc)
    lists = [suppress(z,xy) for z in db]
    alerts = [ix[db[arm,ix] >= LIMIT_DB] for arm,ix in enumerate(lists)]
    concordance = {"counts_after_1km_nms":[len(ls) for ls in lists],"alerts_after_1km_nms":[len(a) for a in alerts],
                   "nms_top12_counts":[len(ls[:TOP]) for ls in lists],
                   "both_clocks_exact_cell_alarm_overlap":len(set(alerts[0]) & set(alerts[1])),
                   "both_clocks_top12_pairs_500m":match(xy[lists[0][:TOP]],xy[lists[1][:TOP]],500),
                   "threshold_db":LIMIT_DB,"reference_loaded":False}
    candidate_hash = sha(b"".join(np.column_stack((cell[ls],db[arm,ls])).astype("<f8").tobytes() for arm,ls in enumerate(lists)))
    blind = {"candidate_hash_sha256":candidate_hash,"aggregate":concordance,"complex_numerical_check":numeric,
             "actual_wave_bytes":sum(r["bytes"] for _,_,r in raw),
             "anonymous_wave_receipts":[r for _,_,r in raw],"identifiable_candidates_retained":0}
    write("blind_receipt.json",blind)
    print("Blind scoring sealed",concordance,flush=True)
    result = after_lock(cell,xy,eligible,lists,db,concordance)
    result["blind_receipt_sha256"] = sha((HERE/"blind_receipt.json").read_bytes())
    result["formal_metrics"] = None
    write("reference_receipt.json",result)
    print("Independent reference overlay",result,flush=True)


if __name__ == "__main__":
    main()
