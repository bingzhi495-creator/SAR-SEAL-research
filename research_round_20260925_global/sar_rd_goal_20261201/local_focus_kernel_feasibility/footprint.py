"""Evaluate local short-aperture focusing work and matched signal readout."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DATES = ("20200824", "20200910")
RADIUS = 120
GRID = 20
PULSES = 256
RANKS = (32, 128, 512)
BATCH = 192


def footprint_counts(used):
    rows = np.flatnonzero(used.any(axis=1))
    if not len(rows):
        return 0, 0, 0, 0
    selected = used[rows]
    first = np.argmax(selected, axis=1)
    stop = used.shape[1] - np.argmax(selected[:, ::-1], axis=1)
    return int(used.sum()), int(np.sum(stop - first)), len(rows), int(rows[-1] - rows[0] + 1)


def verify_subset_footprint(t, left, n):
    touched = defaultdict(set)
    for rows, bins in zip(t, left):
        for row, lo in zip(rows, bins):
            touched[row].update((lo,lo+1))
    expected = (sum(len(v) for v in touched.values()),
                sum(max(v)-min(v)+1 for v in touched.values()),
                len(touched), max(touched)-min(touched)+1)
    mask = np.zeros((n,512),dtype=bool)
    mask[t,left] = True
    mask[t,left+1] = True
    assert footprint_counts(mask)==expected


def route_points(calls, route_counts, domain):
    grid = np.arange(-RADIUS // GRID, RADIUS // GRID + 1)
    offsets = [(int(y),int(x)) for y in grid for x in grid if (x*x+y*y)*GRID**2 <= RADIUS**2]
    retained = {}
    for i,(r,c) in enumerate(calls[:max(route_counts.values()),1:].astype(int)):
        for dy,dx in offsets:
            row,col = r+dy,c+dx
            top,left = row//512*512,col//512*512
            tile = domain.get((top,left))
            y,x = row-top,col-left
            if tile is not None and y < tile.shape[0] and x < tile.shape[1] and tile[y,x]:
                retained.setdefault((row,col),i)
    assert retained
    points = np.array(list(retained))
    first_route = np.array(list(retained.values()))
    return points, first_route, len(offsets)


def traces(phase_coordinates, params, coordinates):
    center,row,col = coordinates.T
    t = center.astype(int)[:,None] + np.arange(-PULSES//2,PULSES//2)
    bins,_,_ = phase_coordinates(params,t,row[:,None],col[:,None])
    left = np.floor(bins).astype(int)
    mid = center - .5
    _,frequency,chirp = phase_coordinates(params,mid,row,col)
    steps = t-mid[:,None]
    cycles = steps*frequency[:,None] + .5*chirp[:,None]*steps**2
    return t,left,bins-left,cycles


def energy(samples, cycles):
    phase = np.exp(-2j*np.pi*cycles)
    short = slice((PULSES-64)//2,(PULSES+64)//2)
    taper, small = np.hanning(PULSES), np.hanning(64)
    return np.column_stack((
        np.abs((samples[:,short]*phase[:,short]) @ small)**2 / np.dot(small,small),
        np.abs((samples*phase) @ taper)**2 / np.dot(taper,taper),
        np.abs((samples*phase.conj()) @ taper)**2 / np.dot(taper,taper)))


def scalar_energy(samples, cycles):
    import math
    from cmath import exp
    n = len(samples)
    weights = [(1-math.cos(2*math.pi*i/(n-1)))*.5 for i in range(n)]
    result = sum(x*w*exp(-2j*math.pi*f) for x,f,w in zip(samples,cycles,weights))
    return abs(result)**2 / sum(w*w for w in weights)


def paired_slc(path, coordinates):
    raw = np.load(path,mmap_mode="r",allow_pickle=False)
    a,b = coordinates[:,1:].T
    y,x = np.floor(a).astype(int),np.floor(b).astype(int)
    use = (y >= 0) & (y < raw.shape[0]-1) & (x >= 0) & (x < raw.shape[1]-1)
    a,b,y,x = a[use],b[use],y[use],x[use]
    dy,dx = a-y,b-x
    values = (1-dx)*(1-dy)*abs(raw[y,x])**2 + dx*(1-dy)*abs(raw[y,x+1])**2
    values += (1-dx)*dy*abs(raw[y+1,x])**2 + dx*dy*abs(raw[y+1,x+1])**2
    out = np.full(len(coordinates),np.nan)
    out[use] = values
    return out


def compare_images(site_rows):
    all_rows = np.vstack(site_rows)
    usable = np.all(np.isfinite(all_rows) & (all_rows > 0),axis=1)
    a = all_rows[usable]
    def rank(scores):
        return {key:float(spearmanr(scores[:,j],scores[:,3]).statistic)
                for j,key in enumerate(("correct_64", "correct_256", "reversed_256"))}
    local = []
    for chip in site_rows:
        ok = np.all(np.isfinite(chip) & (chip > 0),axis=1)
        if np.count_nonzero(ok)<8:
            continue
        clean = np.log(chip[ok])
        local.append(clean - np.median(clean,axis=0))
    return dict(comparisons=int(len(a)),pooled_spearman=rank(a),
                chips_with_at_least_eight=len(local),within_chip_median_adjusted_spearman=rank(np.vstack(local)))


def scan(data, day):
    sys.path.insert(0,str(HERE.parent/"west_complete_rd_fallback"))
    from extract_native import calls_for,choose_native_crops,radar
    sys.path.insert(0,str(HERE.parent/"within_scene_context"))
    from context import masks

    calls = calls_for(data,day)["full"]
    threshold_path = HERE.parent/"dense_polar_channels"/"thresholds.json"
    lock = json.loads(threshold_path.read_bytes())["locks"]["aligned"]["cal_recall80"]
    counts = {f"top{k}":k for k in RANKS}
    counts["july_high_recall"] = int(np.count_nonzero(calls[:,0]>=lock))
    assert np.all(calls[:-1,0]>=calls[1:,0])
    domain = masks(data,day,"full")
    points, first_route, disk_size = route_points(calls,counts,domain)
    files, inventory = radar.raw_paths(day)
    assignment, geometry = choose_native_crops(day,points,files)
    moved = defaultdict(list)
    supported = np.zeros(len(points),bool)
    for i,(key,where,width,_,strict) in assignment.items():
        if width==PULSES:
            moved[key].append((i,where,strict))
            supported[i] = True
    target_rows = {name: np.zeros((2,4),dtype=np.int64) for name in counts}
    active_chips = {name:0 for name in counts}
    site_rows = defaultdict(list)
    proof_count = [0, 0]
    worst = 0.
    nominal = np.zeros(len(points),bool)
    verified_footprints = 0
    for chip_number,(key, group) in enumerate(moved.items()):
        _,n,*rest = files[key]
        raw_vh = np.load(rest[1],mmap_mode="r",allow_pickle=False)
        raw_vv = np.load(rest[0],mmap_mode="r",allow_pickle=False)
        ix, loc, strict = zip(*group)
        ix, loc = np.asarray(ix),np.asarray(loc)
        nominal[ix] = strict
        flags = {name: first_route[ix]<limit for name,limit in counts.items()}
        for name, mask in flags.items():
            active_chips[name] += int(mask.any())

        for pol,(params,raw) in enumerate(zip(geometry[key],(raw_vv,raw_vh))):
            visits = {name: np.zeros((n,512),dtype=bool) for name,mask in flags.items() if mask.any()}
            results = []
            for start in range(0,len(ix),BATCH):
                end = min(start+BATCH,len(ix))
                t,left,frac,cycles = traces(radar.phase_coordinates,params,loc[start:end])
                assert np.min(t)>=0 and np.max(t)<n and np.min(left)>=0 and np.max(left)+1<512
                if chip_number<8 and start==0:
                    verify_subset_footprint(t[:16],left[:16],n)
                    verified_footprints += 1
                for name, used in visits.items():
                    selected = flags[name][start:end]
                    used[t[selected],left[selected]] = True
                    used[t[selected],left[selected]+1] = True
                x = raw[t,left]*(1-frac)+raw[t,left+1]*frac
                focused = energy(x,cycles)
                if pol==1:
                    results.append(focused)
                estimate = scalar_energy(x[0],cycles[0])
                observed = focused[0,1]
                worst = max(worst,float(abs(observed-estimate)/max(estimate,1e-30)))
                proof_count[pol] += 1
            if pol==1:
                slc = radar.ROOT/"later_paired_focus"/"private"/day/f"{key}.npy"
                paired = np.column_stack((np.vstack(results),paired_slc(slc,loc)))
                locked = flags["july_high_recall"]
                site_rows["largest_route"].append(paired)
                site_rows["july_high_recall"].append(paired[locked])
                site_rows["july_high_recall_nominal"].append(paired[locked & nominal[ix]])
            for name, used in visits.items():
                target_rows[name][pol] += footprint_counts(used)

    rows = sum(n for _,n,_,_,_ in files.values())
    searched_cells = int(sum(a.sum() for a in domain.values()))
    output = {}
    for name,limit in counts.items():
        route = first_route<limit
        a,b,r,s = target_rows[name].sum(axis=0).tolist()
        measured = int((route & supported).sum())
        output[name] = dict(candidates=limit, routed_ground_centers=int(route.sum()),
            ground_fraction=int(route.sum())/searched_cells,
            complete_short_focus_centers=measured,
            also_nominal_aperture_centers=int((route&nominal).sum()), chips=active_chips[name],
            unique_samples_dual=a, contiguous_range_span_samples_dual=b,
            touched_polarization_rows=r, full_touched_rows_samples_dual=r*512,
            contiguous_polarization_rows=s, full_contiguous_rows_samples_dual=s*512,
            exact_samples_fraction=a/(rows*512*2), contiguous_range_fraction=b/(rows*512*2),
            full_touched_rows_fraction=r/(rows*2), full_contiguous_rows_fraction=s/(rows*2),
            direct_complex_terms_dual=int(measured*PULSES*2))
    assert worst < 1e-8 and all(v["complete_short_focus_centers"]<=v["routed_ground_centers"] for v in output.values())
    return dict(inventory=inventory, source_rows_per_pol=rows, source_samples_dual=rows*512*2,
        searched_ground_cells=searched_cells, disk_cells_without_clipping=disk_size, routes=output,
        checked_sums_vv_vh=proof_count, maximum_relative_error=worst,
        independent_set_footprints=verified_footprints,
        phase_and_slc={name:compare_images(rows) for name,rows in site_rows.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("research",type=Path)
    args = parser.parse_args()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(args.research)
    all_results = {}
    for day in DATES:
        all_results[day] = scan(args.data,day)
        print(day,all_results[day],flush=True)
    report = dict(dates=all_results, roi_radius_m=RADIUS, ground_step_m=GRID,
                  aperture_pulses=PULSES, range_width=512, used_vessel_labels=False,
                  source="ordinary public OpenSAR measured native complex VV and VH",
                  contains_timing_measurements=False)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
