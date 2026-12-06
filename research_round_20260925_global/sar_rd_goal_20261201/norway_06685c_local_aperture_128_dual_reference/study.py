
"""Bounded public Norway native 64/128 replay with vessel and fixed-mark references."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FIXED = BASE / "norway_06685c_fixed_AIS_echo_response"
MEMBER = BASE / "norway_06685c_ais_grid_membership"
AREA = BASE / "norway_06685c_focused_clock_water"
PROTOCOL_SHA = "00cf53d461285a97b39cdc117d0a3ce3172b8919ebb92f8f959eea3e5dc4e294"
RANGE_LAGS = np.arange(-80, 81)
MAX_OBJECTS = 192


def load(path):
    return json.loads(path.read_bytes())


def write(folder, name, content):
    target = folder / name
    if target.exists():
        raise FileExistsError("Use an independent result directory")
    target.write_text(json.dumps(content, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return sha256(target.read_bytes()).hexdigest()


def cohorts(source, domain):
    match = source["M"]
    ordinary, extent, domain_scope = match["old_regions"](domain)
    registry = runpy.run_path(str(BASE / "norway_06685c_civil_ferrybox_join/known_ais.py"))
    hydro = runpy.run_path(str(BASE / "norway_06685c_hydrographic_echo_transfer/study.py"))
    marks = runpy.run_path(str(BASE / "norway_06685c_historical_marks_native/study.py"))
    with ThreadPoolExecutor(3) as pool:
        shapes = pool.submit(source["geometry_retry"])
        vessels = pool.submit(source["transient_retry"], match["acquire"], extent)
        fixed = pool.submit(marks["archive_rows"], hydro)
        tracks, ais_proof = vessels.result()
        data = shapes.result()
        chart, chart_proof = fixed.result()
    _, keys = match["historic_keys"](tracks, ordinary, data["packets"])
    geo, geo_proof = match["cells_and_times"](data, load(AREA / "audit.json"))
    original, _, _ = source["prelock"](data, tracks, keys, geo, load(MEMBER / "audit.json"))
    authority, types = registry["read_route"](registry["ROUTES"]["historic_static_registry"], {int(k) for k in keys})
    civil = {k for k in keys if registry["lookup_types"](types, {int(k)})["civilian_consistent_registry_keys"] == 1}
    if len(civil) != 1:
        raise ValueError("Historical civilian ship registry check failed")
    entries = []
    for group, key, start, *_ in original:
        scope = geo[group]
        t = scope["times"][start:start+64].mean()
        moving, _, _ = source["trajectory"](tracks[key], float(t), scope)
        cell = match["cell_at"](match["interpolated"](tracks[key], float(t), 30.)[0], 250)
        entries.append(("ais_vessel", key, group, start, cell, moving, key in civil))
    joined = set()
    for code, _, lon, lat, _ in chart:
        cell = match["cell_at"](match["TO_GRID"].transform(lon, lat), 250)
        accepted = {g for g in source["src"].GROUPS if cell in geo[g]["cells"][250]["focus_6_shared"]}
        if accepted:
            joined.add(code)
        for g in sorted(accepted):
            scope = geo[g]
            a, _, _ = match["fixed_cell_times"](cell, 250, scope)
            start = int(np.searchsorted(scope["times"], a))
            height = match["STUDY"]["CORE"]["altitude"](scope["heights"], np.array(lon), np.array(lat))
            xyz = source["src"].GEO.xyz(np.array(lon), np.array(lat), np.array(height))
            def stationary(t, h, ll=(lon, lat), z=height, location=xyz):
                value = location if h == 0 else source["src"].GEO.xyz(np.array(ll[0]), np.array(ll[1]), np.array(z+h))
                return np.broadcast_to(value, (len(t), 3))
            entries.append(("fixed_aid", code, g, start, cell, stationary, False))
    if len(joined) != 29:
        raise ValueError(f"Archived fixed reference cohort changed: {len(joined)}")
    return data, geo, entries, dict(ais=ais_proof, ship_register=authority, fixed_archive=chart_proof,
                                    ordinary_historical_geographic_area=domain_scope,
                                    public_geometry_metadata_bytes=sum(r["bytes"] for r in geo_proof))


def geometry_support(source, data, part, cell, start, n):
    match = source["M"]
    physics = match["STUDY"]["CORE"]
    clock, axes, command, bands, limits, _, _ = part["aperture"]
    if start < 0 or start+n > len(clock[0]):
        return {"range": False, "phase": False, "beam": False}
    m = slice(start, start+n)
    i, j = (250*v for v in cell)
    lons, lats = match["TO_WGS"].transform(i+np.array([0,0,250,250]), j+np.array([0,250,0,250]))
    altitude = physics["altitude"](part["heights"], lons, lats)
    orbit = data["production"]["orbit"]
    carrier = data["production"]["carrier"]
    minimum, maximum = bands[6]
    taper = np.hanning(n)
    passed_r, passed_b, passed_p = True, True, True
    for h in (-5, 0, 5):
        coords = source["src"].GEO.xyz(lons, lats, altitude+h)[None,:,:]
        for t, ax in zip(clock, axes, strict=True):
            tt = t[m][None,None,:]
            angles = [v[m][None,None,:,:] for v in ax[:3]]
            ranges, lo, hi = physics["geometry"](orbit, coords, tt, *angles)
            passed_r &= bool(ranges.min()>=limits[0] and ranges.max()<=limits[1])
            offset = command["focus"][m]
            passed_b &= bool((lo-offset).min()>=minimum+.05 and (hi-offset).max()<=maximum-.05)
            dt = tt - tt.mean(axis=-1,keepdims=True)
            delta = ranges-ranges.mean(axis=-1,keepdims=True)
            residual = delta-(delta*dt).sum(axis=-1,keepdims=True)/(dt*dt).sum(axis=-1,keepdims=True)*dt
            coherence = abs(np.exp(-4j*np.pi*carrier/source["C"]*residual)@taper/taper.sum())**2
            passed_p &= bool(coherence.min()>=.5)
    return {"range": passed_r, "phase": passed_p, "beam": passed_b}


def plan(source, data, geo, entries):
    result = []
    blocks = set()
    stats = {}
    for role, identity, group, window, cell, traj, civil in entries:
        stats.setdefault(role, Counter())
        stats[role]["prior_encounters"] += 1
        part = geo[group]
        raw_start = window-32
        guards = [geometry_support(source,data,part,cell,s,n) for s,n in [(window,64),(raw_start,128)]]
        for n, support in zip((64,128), guards, strict=True):
            stats[role][f"range_{n}"] += support["range"]
            stats[role][f"range_phase_{n}"] += support["range"] and support["phase"]
            stats[role][f"strict_{n}"] += all(support.values())
        if not all(v["range"] for v in guards):
            continue
        head = data["packets"][group][0]
        primary_clocks, _, _, _, _, _, origins = part["aperture"]
        t = primary_clocks[0][raw_start:raw_start+128]
        ranges = source["path"](part["orbit"],traj,t,0.)
        c = source["C"]
        freq = source["src"].FS
        origin = float(origins[0 if group == 30 else 1])
        samples = (ranges-origin)*2*freq/c
        chirp = round(freq*head["tx_pulse_length"])
        a = int(np.floor(samples.min()))+RANGE_LAGS[0]
        b = int(np.floor(samples.max()))+RANGE_LAGS[-1]+2
        if not 0<=a<b<=23684-chirp+1:
            continue
        rows = tuple(range(raw_start//89,(raw_start+127)//89+1))
        cols = tuple(range(a//1481,(b+chirp-2)//1481+1))
        blocks.update((group,y,x) for y,x in product(rows,cols))
        result.append((role,identity,group,raw_start,civil,guards,ranges,samples,rows,cols))
        stats[role]["local_range_eligible"] += 1
    if len(blocks)>MAX_OBJECTS or not result:
        raise ValueError(f"Actual targeted public read out of bounds: {len(blocks)}")
    return result, sorted(blocks), stats


def compute(source, data, tiles, look):
    role, identity, g, start, civil, guards, ranges, samples, rows, cols = look
    h = data["packets"][g][0]
    fam = np.vstack([np.hstack([tiles[g,y,x] for x in cols]) for y in rows])
    within = start-rows[0]*89
    iq = fam[within:within+128].astype(np.complex128)
    tx = np.arange(round(source["src"].FS*h["tx_pulse_length"]))/source["src"].FS
    chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*tx+.5*h["tx_ramp_rate"]*tx*tx))/np.sqrt(len(tx))
    rc = fftconvolve(iq,chirp[None,::-1].conj(),axes=1,mode="valid")
    points = samples[:,None]-cols[0]*1481+RANGE_LAGS
    ix = np.floor(points).astype(int)
    if ix.min()<0 or ix.max()+1>=rc.shape[1] or len(rc)!=128:
        raise ValueError("Some projected trajectory lacks observed compressed samples")
    j = len(rc[0])//2
    direct = abs(np.vdot(chirp,iq[0,j:j+len(chirp)])-rc[0,j])/np.max(abs(rc))
    if direct >= 1e-10:
        raise ValueError("Independent direct complex correlation failed")
    r = np.arange(128)[:,None]
    freq = data["production"]["carrier"]
    phase = np.exp(4j*np.pi*freq/source["C"]*(ranges-ranges.mean()))
    signal = (rc[r,ix]*(1-(points-ix))+rc[r,ix+1]*(points-ix))*phase[:,None]
    output = []
    for length,q in ((64,signal[32:96]),(128,signal)):
        time = q*np.hanning(length)[:,None]
        spectrum = np.fft.fftshift(np.fft.fft(time,axis=0,norm="ortho"),axes=0)
        power = np.abs(spectrum)**2
        u0 = length//2
        center = len(RANGE_LAGS)//2
        # Compare the 33 columns centered on projected range, using identical regions of each spectrum.
        w = power[:,center-16:center+17]
        foreground = np.quantile(w[:,8:25],.95)
        background = np.median(np.concatenate((w[:,:8],w[:,25:]),axis=1))
        base = power[u0,center]
        compare = [power[u0+v*length//8,center] for v in (-1,1)]
        compare += [power[u0,center+v*64] for v in (-1,1)]
        if min(foreground,background,base,min(compare))<=0:
            raise ValueError("Window does not supply positive measured power in all comparison locations")
        error = float(np.linalg.norm((np.abs(time)**2).sum(axis=0)-power.sum(axis=0))
                      /np.linalg.norm(power.sum(axis=0)))
        if error>=1e-12:
            raise ValueError("FFT energy mismatch")
        output.append(dict(band_db=float(10*np.log10(foreground/background)),
                           center_wins_all=bool(base>max(compare)),
                           center_over_max_control_db=float(10*np.log10(base/max(compare))),
                           fft_relative_error=error))
    return dict(role=role, identity=identity, group=g, civil=civil, strict_joint=all(guards[1].values()),
                reads=dict(zip(("64","128"),output,strict=True)), direct_relative_error=float(direct))


def describe(entries):
    by_role = {}
    for role in ("ais_vessel", "fixed_aid"):
        cohort = [r for r in entries if r["role"]==role]
        by_role[role] = {"encounters":len(cohort), "distinct_references":len({r["identity"] for r in cohort}),
                         "strict_joint_encounters":sum(r["strict_joint"] for r in cohort),
                         "class_med_band_delta_db":float(np.median(
                             [r["reads"]["128"]["band_db"]-r["reads"]["64"]["band_db"] for r in cohort])),
                         "civil_registry_encounters":sum(r["civil"] for r in cohort),
                         "by_length":{n:dict(median_band_db=float(np.median([r["reads"][n]["band_db"] for r in cohort])),
                                             predicted_centers_exceeding_four_controls=sum(r["reads"][n]["center_wins_all"] for r in cohort),
                                             median_center_over_max_displacement_db=float(np.median(
                                                 [r["reads"][n]["center_over_max_control_db"] for r in cohort])))
                                      for n in ("64","128")}}
    scored = {}
    for g in (30,33):
        def a(n):
            ship = [r["reads"][n]["band_db"] for r in entries if r["role"]=="ais_vessel" and r["group"]==g]
            aids = [r["reads"][n]["band_db"] for r in entries if r["role"]=="fixed_aid" and r["group"]==g]
            delta = np.asarray(ship)[:,None]-np.asarray(aids)[None,:]
            pairs, wins, ties = delta.size, int((delta>0).sum()), int((delta==0).sum())
            return dict(pairs=pairs,wins=wins,ties=ties,auc=(wins+.5*ties)/pairs if pairs else None)
        scored[g] = {n:a(n) for n in ("64","128")}
    return dict(role_aggregates=by_role, controls_by_group_and_length=scored,
                civil_registry_reference={n:dict(encounters=sum(r["civil"] for r in entries),
                    controls_won=sum(r["reads"][n]["center_wins_all"] for r in entries if r["civil"]))
                    for n in ("64","128")},
                max_direct_compression_error=max(r["direct_relative_error"] for r in entries),
                max_rd_energy_error=max(v["fft_relative_error"] for r in entries for v in r["reads"].values()))


def run(args):
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("Reference and support registration changed")
    old = args.ordinary_historical_geometry.resolve(strict=True)
    if old.name!="norway_focused_cnn" or any(not (old / f"domain_{g}.wkb").is_file() for g in (30,33)):
        raise ValueError("Expected the previously published pair of ordinary geographic files")
    source = runpy.run_path(str(FIXED/"measure.py"))
    data, geo, entries, evidence = cohorts(source,old)
    planned, blocks, aggregate = plan(source,data,geo,entries)
    lock = dict(protocol_sha256=PROTOCOL_SHA,planned_objects=len(blocks),
                sha256_ordered_opaque_plan=sha256(json.dumps(blocks).encode()).hexdigest(),
                support_by_class=aggregate,admitted_reference_proof=evidence,echo_bytes_before_plan=0)
    receipt = write(args.output,"prelock.json",lock)
    print(json.dumps({"number_of_echo_objects":len(blocks),"grouped_scopes":aggregate}),flush=True)
    if args.plan_only:
        return
    with ThreadPoolExecutor(9) as pool:
        measured = list(pool.map(source["read_wave"],blocks))
    tiles = {key:array for key,array,_ in measured}
    instruments = sorted((r["sha256"],r["bytes"]) for _,_,r in measured)
    results = [compute(source,data,tiles,look) for look in planned]
    summary = dict(prelock_sha256=receipt,measured_raw_arrays=len(measured),
                   raw_echo_bytes=sum(r[1] for r in instruments),
                   raw_parent_group_signature=sha256(json.dumps(instruments).encode()).hexdigest(),
                   analysis=describe(results),formal_scoring_area_km2=0,training_updates=0)
    write(args.output,"receipt.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_historical_geometry",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--plan-only",action="store_true")
    run(parser.parse_args())

