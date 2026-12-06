"""Blindly scan exactly covered, prelocked Baltic IW3 civil water."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
from zstandard import ZstdDecompressor


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EARLIER = BASE / "baltic_44a7_iw3_groups1_4_reference"
OLD = BASE / "norway_06685c_blind_OS_CFAR" / "detect.py"
G = 1
N = 64
STEP = 250
GUARD = 108
CAP = 16 << 20
OBJECTS = 42
SHIFT = (-48, -24, 0, 24, 48)
CONTEXT = np.r_[np.arange(-59, -11), np.arange(12, 60)]
TO_LOCAL = Transformer.from_crs(6933, 32633, always_xy=True)
WGS_LOCAL = Transformer.from_crs(4326, 32633, always_xy=True)
RADII = (120, 200, 240)


def sha(raw):
    return sha256(raw).hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def save(name, value):
    path = HERE/name
    raw = (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Locked output differs: {name}")
    if not path.exists():
        path.write_bytes(raw)
    return sha(raw)


def admission(prior, chart):
    raw = runpy.run_path(str(BASE/"gdansk_gdynia_native_geometry"/"measure.py"))
    import measure as geo
    src = raw["sources"]
    src.EPOCH, src.GPS_AT_EPOCH = raw["EPOCH"], raw["GPS_EPOCH"]
    with ThreadPoolExecutor(4) as pool:
        pf = pool.submit(raw["get_production"])
        nf = pool.submit(prior["sources_for_group"],raw,src,G)
        cf = pool.submit(src.read,src.CMR,15000,params={"concept_id":"G3275916855-ASF","page_size":1})
        native = nf.result()
        cmr, cmr_receipt = cf.result()
        prod, cal = prior["production_iw3"](raw,geo,*pf.result())
    proved = json.loads((EARLIER/"geometry_lock.json").read_bytes())
    g = proved["groups"][str(G)]
    poly, item = prior["footprint"](src,json.loads(cmr)["feed"]["entry"],native)
    ocean, ocean_proof = geo.load_ocean(chart,poly.bounds)
    cells = geo.grid(poly,ocean,STEP)
    grid, counts, origin = prior["cover_windows"](geo,native,prod,cells)
    current_hash = sha(json.dumps(sorted((x,y,v[1]) for (x,y),v in grid.items())).encode())
    if (current_hash != g["chosen_grid_hash"] or len(grid)!=g["water_cells"] or item!=g["ASF"]
        or ocean_proof!=g["chart"] or json.loads(json.dumps(cal))!=proved["production"]
        or native["receipts"]!=g["radar_metadata"] or {str(k):v for k,v in counts.items()}!=g["chosen_windows"]):
        raise ValueError("Prior geometry-only footprint, precise calibration, or window membership changed")
    sizes, cat = prior["list_objects"](src,native)
    return geo,src,native,prod,poly,grid,origin,sizes,cat,cmr_receipt


def native_support(geo, native, prod, grid, origin, speed):
    grouped = defaultdict(list)
    for cell, (_, start) in sorted(grid.items()):
        grouped[start].append(cell)
    exposed = {}
    for s, pairs in grouped.items():
        cells = np.asarray(pairs, dtype=int)
        corner_x = cells[:,0,None]*STEP+np.array([0,0,STEP,STEP])
        corner_y = cells[:,1,None]*STEP+np.array([0,STEP,0,STEP])
        xyz = geo.xyz(*geo.inverse(corner_x,corner_y))
        q = native["q"]
        tx = native["t"][s:s+N] - q["rank"]*q["pri"]
        t = tx - tx.mean()
        path, _ = geo.two_way(prod["orbit"],xyz,tx)
        phase_scale = 2*prod["carrier"]/geo.C
        fd = -phase_scale*(path @ t)/(t @ t)
        index = (path-origin)/native["dr"]
        lo = np.floor(index.min((1,2))).astype(int)-1
        hi = np.ceil(index.max((1,2))).astype(int)+1
        flop = ((fd.min(1)-phase_scale*speed)*q["pri"]+.5)*N
        fhip = ((fd.max(1)+phase_scale*speed)*q["pri"]+.5)*N
        bound = np.c_[lo,hi,np.floor(flop).astype(int)-1,np.ceil(fhip).astype(int)+1]
        exposed.update({c:(s,tuple(map(int,v))) for c,v in zip(pairs,bound,strict=True)
                        if v[1]+GUARD<native["native_bins"] and v[0]>=GUARD and v[3]-v[2]+1<N})
    return exposed


def max_connected(cells):
    remainder = set(cells)
    best = set()
    for first in sorted(cells):
        if first not in remainder:
            continue
        current = {first}
        todo = [first]
        remainder.remove(first)
        while todo:
            x,y = todo.pop()
            for other in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if other in remainder:
                    current.add(other)
                    todo.append(other)
                    remainder.remove(other)
        if len(current)>len(best):
            best = current
    return best


def stripe(native, exposed, sizes):
    sy,sx = native["block_shape"]
    groups = (native["cols"]+sx-1)//sx
    summary = {}
    selected = None
    priority = None
    for x in range(groups-2):
        low = x*sx
        high = min((x+3)*sx,native["cols"])-native["chirp"]
        cases = {cell:(s,b) for cell,(s,b) in exposed.items()
                 if b[0]-GUARD>=low and b[1]+GUARD<=high}
        rows = sorted({v[0] for v in cases.values()})
        objects = [(s//sy,j) for s in rows for j in range(x,x+3)]
        byte_count = sum(sizes[k] for k in objects)
        largest = max_connected(cases)
        summary[x] = dict(eligible_cells=len(cases), largest_4_connected_cell_count=len(largest),
                          maximum_control_guard_raw_sample_count=GUARD,
                          object_count=len(objects), compressed_bytes=byte_count)
        value = (-len(largest),-len(cases),x)
        if cases and len(objects)<=OBJECTS and byte_count<=CAP and (priority is None or value<priority):
            priority, selected = value,(x,cases,largest,rows,objects)
    if selected is None:
        raise ValueError("No strip meets fixed raw-object and connected-water constraints")
    return selected,summary


def read_row(src,native,s,x,sizes):
    sy,sx = native["block_shape"]
    y = s//sy
    i = s%sy
    raws = []
    receipts = []
    for j in range(x,x+3):
        length = sizes[y,j]
        b,r = src.read(native["base"]+f"echo/c/{y}/{j}", length, class_="public_iw3_clean_echo")
        if r["http"]!=200 or r["bytes"]!=length or sha(b)!=r["sha256"]:
            raise ValueError("Actual open raw file differs from publisher length or receipt")
        clear = ZstdDecompressor().decompress(b,max_output_size=8*sy*sx)
        decoded = np.frombuffer(clear,dtype="<c8").reshape(sy,sx)
        raws.append(decoded[i:i+N,:min(sx,native["cols"]-j*sx)])
        receipts.append((y,j,length,r["sha256"]))
    iq = np.hstack(raws).astype(np.complex128)
    if iq.shape[0]!=N or not np.isfinite(iq).all() or not np.all(np.any(iq!=0,axis=1)):
        raise ValueError("A prelocked strip pulse had absent or invalid original echo")
    t = np.arange(native["chirp"])/native["fs"]
    q = native["q"]
    kernel = np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*t+q["tx_ramp_rate"]*t*t/2))/np.sqrt(len(t))
    rc = fftconvolve(iq,kernel[None,::-1].conj(),axes=1,mode="valid")
    checks = ((0,0),(31,rc.shape[1]//2),(63,rc.shape[1]-1))
    direct = max(abs(rc[a,b]-np.vdot(kernel,iq[a,b:b+len(kernel)])) for a,b in checks)
    tapered = rc*np.hanning(N)[:,None]
    power = abs(np.fft.fftshift(np.fft.fft(tapered,axis=0,norm="ortho"),axes=0))**2
    energy = np.sum(abs(tapered)**2)
    error = float(direct/np.max(abs(rc)))
    parseval = float(abs(np.sum(power)-energy)/energy)
    if not np.isfinite(power).all() or error>1e-10 or parseval>1e-12:
        raise ValueError("Independent direct range compression or FFT energy check exceeded tolerance")
    return power,receipts,(error,parseval)


def agrees_with_controls(power,f,r):
    freqs = (np.arange(f-1,f+2)%N)[:,None,None,None]
    columns = r+np.asarray(SHIFT)[:,None]+np.arange(-1,2)
    reference = power[freqs,columns[None,:,:,None]+CONTEXT]
    denominator = np.partition(reference,71,axis=-1)[...,71]
    if np.any(denominator<=0.) or not np.isfinite(denominator).all():
        raise ValueError("Same-Doppler training windows do not contain real positive energy")
    peaks = (power[freqs,columns[None,:,:,None]][...,0]/denominator).max(axis=(0,2))
    target = peaks[SHIFT.index(0)]
    guard = max(v for s,v in zip(SHIFT,peaks,strict=True) if s!=0)
    return bool(target>=10**.8 and target>guard)


def row_values(nor,x,s,power,selected,native):
    base = x*native["block_shape"][1]
    cells = sorted(k for k,v in selected.items() if v[0]==s)
    bounds = np.array([selected[k][1] for k in cells],dtype=int)-np.array([base,base,0,0])
    if any(lo<GUARD or hi+GUARD>=power.shape[1] for lo,hi,_,_ in bounds):
        raise ValueError("No inferred or zero-filled range allowed inside prelocked search")
    score,peaks,opps = nor["search_frame"](power,bounds)
    xy = np.asarray(cells,dtype=int)*STEP+STEP//2
    east,north = TO_LOCAL.transform(*xy.T)
    before = []
    after = []
    cached_gate = {}
    n = 0
    for (lo,hi,a,b),e,j in zip(bounds,east,north,strict=True):
        f_test = np.arange(a,b+1)%N
        r_test = np.arange(lo,hi+1)
        view = score[np.ix_(f_test,r_test)]
        n+=int(view.size)
        i,k = np.unravel_index(np.argmax(view),view.shape)
        normalized = float(view[i,k]/nor["multiplier"](int(view.size)))
        if normalized<=1.:
            continue
        f,r = int(f_test[i]),int(r_test[k])
        result = (normalized,G,s,f,r+base,float(e),float(j))
        before.append(result)
        if (f,r) not in cached_gate:
            cached_gate[f,r] = agrees_with_controls(power,f,r)
        if cached_gate[f,r]:
            after.append(result)
    return before,after,dict(confirmed_cells=len(cells),unique_native_opportunities=opps,
                              total_native_opportunities_with_reuse=n,OS_local_maxima=peaks)


def associations(prior,geo,src,native,prod,poly,grid,origin,archive,candidates,component):
    refs, official, _ = prior["refs"](geo,src,{G:(native,grid,origin,poly)},archive)
    rows = refs[G]
    out = {}
    for name in candidates:
        calls = candidates[name]
        d = np.full((len(rows),len(calls)), np.inf)
        mask = []
        for i,(_,s,t,bracket,speed) in enumerate(rows):
            a,b,lo,hi = bracket
            point = lo+(hi-lo)*((t-a)/(b-a))
            x,y = WGS_LOCAL.transform(*point)
            cell = tuple(np.floor(np.asarray(geo.equal_area(*point))/STEP).astype(int))
            mask.append((speed>=prior["SPEED_KNOT"],cell in component))
            for j,(_,g,ss,_,_,e,n) in enumerate(calls):
                if g==G and s==ss:
                    d[i,j] = np.hypot(x-e,y-n)
        def hits(matrix,rt):
            within = matrix<=rt
            left,right = linear_sum_assignment(np.where(within,matrix,1e9))
            return int(np.count_nonzero(within[left,right]))
        row_mask = np.asarray(mask,dtype=bool).reshape(-1,2)
        matched = {v:hits(d,v) for v in RADII}
        out[name] = dict(all_reference_matches=matched,
                         moving_reference_matches={v:hits(d[row_mask[:,0]],v) for v in RADII},
                         unresolved_alarms={v:len(calls)-c for v,c in matched.items()})
    return dict(sparse_reference_source=official, blind_detector_associations=out,
                exact_4_connected_component_reference_count=sum(int(v[1]) for v in mask),
                exact_4_connected_component_moving_reference_count=sum(int(v[0] and v[1]) for v in mask),
                full_vessel_inventory_available=False, no_reference_coordinates_saved=True)


def run(archive,chart):
    nor = runpy.run_path(str(OLD))
    prior = runpy.run_path(str(EARLIER/"study.py"))
    geo,src,native,prod,poly,grid,origin,sizes,receipt,cmr = admission(prior,chart)
    print("Published all-water geometry reproduced without AIS",len(grid),flush=True)
    arm = native_support(geo,native,prod,grid,origin,nor["LOS_SPEED"])
    (x,selected,component,rows,objects),enumerated = stripe(native,arm,sizes)
    bytes_planned = sum(sizes[o] for o in objects)
    locked = save("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL_ZH.md").read_bytes()),
                  source_sha256=sha(Path(__file__).read_bytes()),
                  ranking_source_sha256=sha(OLD.read_bytes()),
                  previous_full_geometry_sha256=sha((EARLIER/"geometry_lock.json").read_bytes()),
                  frozen_domain_sha256=fingerprint(sorted((c,v) for c,v in selected.items())),
                  largest_connected_component_sha256=fingerprint(sorted(component)),
                  general_native_support_cells=len(arm),chosen_fast_chunk_columns=list(range(x,x+3)),
                  exact_objects=sorted((a,b,sizes[a,b]) for a,b in objects), total_planned_bytes=bytes_planned,
                  chosen_water_cells=len(selected), largest_connected_cells=len(component),
                  publisher_index=receipt, ASF_current_receipt=cmr, evaluated_geometry_columns=enumerated,
                  pre_wave_pre_reference=True))
    print("Pre-wave lock",locked,"cols",x,x+2,"full and connected cells",len(selected),len(component),
          len(objects),bytes_planned,flush=True)
    orig = []
    cond = []
    measured = []
    by_window = {}
    with ThreadPoolExecutor(6) as pool:
        work = {s:pool.submit(read_row,src,native,s,x,sizes) for s in rows}
        for s,future in work.items():
            power,pieces,errors = future.result()
            a,b,stats = row_values(nor,x,s,power,selected,native)
            orig.extend(a)
            cond.extend(b)
            measured.extend(pieces)
            by_window[s] = dict(stats, original_alarms_before_NMS=len(a), range_control_before_NMS=len(b),
                                direct_FFT_error=errors)
            print("Read and scored",s,stats["confirmed_cells"],len(a),len(b),flush=True)
    if len(measured)!=len(objects) or sum(v[2] for v in measured)!=bytes_planned or {
            (a,b) for a,b,_,_ in measured}!=set(objects):
        raise ValueError("Measured public wave objects do not span all prelocked water cells")
    baseline,a = nor["dedup"](orig)
    passed,b = nor["dedup"](cond)
    blind = save("blind.json",dict(prelock_sha256=locked, before_AIS=True, final_searched_cells=len(selected),
                final_conditional_water_km2=len(selected)*.0625,
                contiguous_largest_water_km2=len(component)*.0625, measured_Wave_objects=sorted(measured),
                compressed_echo_bytes=bytes_planned, stats_per_window=by_window,
                baseline_original=a, with_8dB_matched_range_gate=b,
                original_alerts_per_km2=len(baseline)/(len(selected)*.0625),
                range_gated_alerts_per_km2=len(passed)/(len(selected)*.0625),
                blind_alarm_sha256=fingerprint((baseline,passed)), alarm_positions_saved=False))
    print("Blind output locked",blind,len(baseline),len(passed),flush=True)
    official = associations(prior,geo,src,native,prod,poly,{k:grid[k] for k in selected},origin,archive,
                            dict(original=baseline,matched_gate=passed),component)
    locked_ais = save("ais.json",dict(wave_and_alarm_lock_sha256=blind,**official, formal_confirmation_scored=False))
    print("Completed official association",locked_ais,official,flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("official_ordinary_archive",type=Path)
    parser.add_argument("verified_public_ocean",type=Path)
    args = parser.parse_args()
    run(args.official_ordinary_archive,args.verified_public_ocean)
