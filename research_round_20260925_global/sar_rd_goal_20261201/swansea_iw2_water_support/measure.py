"""Measure an anonymous, range/beam/phase-conditional Swansea search-water raster."""
from hashlib import sha256
import json
from itertools import groupby
import sys

import numpy as np
from shapely.geometry import box

from sources import GEO, HIST, HERE, SOURCE, SWANSEA, CHART_BOUNDS, address_trace, load, undulation

GUARD_SAMPLES = 98
GUARD_METRES = 50.
HEIGHT_OFFSETS = (-5.,0.,5.)
BEAM_OFFSETS = (-.05,0.,.05)
WRONG_CENTRE_SECONDS = .30
DEPTHS = (0.,-1.,-3.,-10.)


def all_pixels_at_depth(raw, transform, lon, lat, depth):
    x = (lon - transform[0,3]) / transform[0,0]
    y = (lat - transform[1,3]) / transform[1,1]
    i0 = np.floor(x.min(axis=1)).astype(int)
    i1 = np.ceil(x.max(axis=1)).astype(int)
    j0 = np.floor(y.min(axis=1)).astype(int)
    j1 = np.ceil(y.max(axis=1)).astype(int)
    if min(i0.min(), j0.min()) < 0 or i1.max() > raw.shape[1] or j1.max() > raw.shape[0]:
        raise ValueError("Candidate grid leaves bounded chart tile support")
    good = np.isfinite(raw) & (raw > -3000.) & (raw < depth)
    integral = np.pad(np.cumsum(np.cumsum(good,axis=0),axis=1),((1,0),(1,0)))
    count = integral[j1,i1] - integral[j0,i1] - integral[j1,i0] + integral[j0,i0]
    return count == (j1-j0)*(i1-i0)


def relative_scan(rc, times, pri, speed, carrier, sweep):
    def lag(block):
        product = np.sum(block[1:] * block[:-1].conj())
        coherence = abs(product) / np.sqrt(np.sum(abs(block[1:])**2)*np.sum(abs(block[:-1])**2))
        return np.angle(product) / (pri*2*np.pi), coherence
    bands = np.array_split(rc[:, GUARD_SAMPLES:-GUARD_SAMPLES], 8, axis=1)
    early = np.array([lag(v[:24]) for v in bands])
    late = np.array([lag(v[-24:]) for v in bands])
    prf = 1/pri
    observed = (late[:,0] - early[:,0] + prf/2) % prf - prf/2
    dt = np.mean(times[-24:]) - np.mean(times[:24])
    model = 2 * speed * carrier / GEO.C * np.deg2rad(sweep) * dt
    return dict(first_last_window_duration_separation_s=float(dt), nominal_signed_change_hz=float(model),
                observed_folded_change_hz=observed.tolist(), observed_median_hz=float(np.median(observed)),
                early_lag_coherence=early[:,1].tolist(), late_lag_coherence=late[:,1].tolist(),
                observed_minus_nominal_hz=(observed-model).tolist())


def phase_power(path, centred, wav):
    residual = path - np.mean(path,axis=-1,keepdims=True)
    velocity = (residual @ centred) / (centred @ centred)
    residual -= velocity[...,None] * centred
    weights = np.hanning(len(centred))
    return abs(np.exp(-4j*np.pi/wav*residual) @ weights / sum(weights))**2


def rle(cells, mask):
    chosen = sorted((int(j),int(i)) for i,j in cells[mask])
    rows = []
    for j, items in groupby(chosen,key=lambda pair:pair[0]):
        indices = [i for j,i in items]
        runs = []
        for _, run in groupby(enumerate(indices),key=lambda pair:pair[1]-pair[0]):
            values = [i for _,i in run]
            runs.append([values[0],values[-1]+1])
        rows.append([j,runs])
    if sum(last-first for _, runs in rows for first,last in runs) != len(chosen):
        raise ValueError("Corrupt raster run-length encoding")
    return rows


def raster(scale, polygon, chart, grid, calibrated, wave_range, crossings, sweep, centre, width):
    raw, transform = chart
    orbit = calibrated["orbit"]
    offset0, dr, tx, tx_alt, timestamps = wave_range
    useful_min = offset0 + GUARD_SAMPLES * dr + GUARD_METRES
    useful_max = offset0 + (width - 1 - GUARD_SAMPLES) * dr - GUARD_METRES
    cells = GEO.grid(polygon,box(*GEO.equal_area(*CHART_BOUNDS[:2]),
                                *GEO.equal_area(*CHART_BOUNDS[2:])),scale)
    xy = cells * scale
    lon, lat = GEO.inverse(xy[:,0,None]+np.array([0,0,scale,scale]),xy[:,1,None]+np.array([0,scale,0,scale]))
    chart_masks = {d:all_pixels_at_depth(raw,transform,lon,lat,d) for d in DEPTHS}
    u = undulation(grid,lon,lat)
    # Candidate acceleration only. Width allowance exceeds any path or expected height variation across ±5 m.
    mid = np.linalg.norm(GEO.xyz(lon,lat,u)-orbit(np.mean(tx)),axis=-1)
    evaluate = np.flatnonzero(chart_masks[0.] & (mid.min(axis=1)<useful_max+400.)
                              & (mid.max(axis=1)>useful_min-400.))
    out_names = ["range","range_phase"]
    for level in crossings:
        out_names.extend(f"beam{level}_{case}" for case in ("nominal","common","wrong"))
    masks = {key:np.zeros(len(cells),dtype=bool) for key in out_names}
    clock_path_delta = 0.
    clock_angle_delta = 0.
    worst_coherence = 1.
    s0 = sweep*(timestamps-centre)
    centred = tx - np.mean(tx)
    wavelength = GEO.C/calibrated["carrier"]
    for ids in np.array_split(evaluate, max(1,(len(evaluate)+159)//160)):
        if not len(ids):
            continue
        low_relative = np.full(len(ids),np.inf)
        high_relative = -low_relative.copy()
        stable = np.ones(len(ids), dtype=bool)
        phase = np.ones(len(ids))
        for alt_height in HEIGHT_OFFSETS:
            target = GEO.xyz(lon[ids],lat[ids],u[ids]+alt_height)
            m0, a0 = GEO.two_way(orbit,target,tx)
            m1, a1 = GEO.two_way(orbit,target,tx_alt)
            clock_path_delta = max(clock_path_delta,float(np.max(abs(m0-m1))))
            clock_angle_delta = max(clock_angle_delta,float(np.max(abs(a0-a1))))
            for distance, alpha in ((m0,a0),(m1,a1)):
                stable &= (distance.min(axis=(1,2))>useful_min) & (distance.max(axis=(1,2))<useful_max)
                rel = alpha - s0
                low_relative = np.minimum(low_relative,rel.min(axis=(1,2)))
                high_relative = np.maximum(high_relative,rel.max(axis=(1,2)))
                phase = np.minimum(phase,phase_power(distance,centred,wavelength).min(axis=1))
        masks["range"][ids] = stable
        masks["range_phase"][ids] = stable & (phase>=.5)
        if np.any(stable):
            worst_coherence = min(worst_coherence,float(np.min(phase[stable])))
        for level,(bound_min,bound_max) in crossings.items():
            gate = stable & (phase>=.5)
            for case,offsets in (("nominal",(0.,)),("common",BEAM_OFFSETS),
                                 ("wrong",(-sweep*WRONG_CENTRE_SECONDS,))):
                choice = gate.copy()
                for shift in offsets:
                    choice &= (low_relative-shift>=bound_min) & (high_relative-shift<=bound_max)
                masks[f"beam{level}_{case}"][ids] = choice

    primary = chart_masks[-1.]
    areas = {key:{f"depth_lt_{d:g}_m_cells":int(np.count_nonzero(mask & chart_masks[d])) for d in DEPTHS}
             for key,mask in masks.items()}
    for key,d in areas.items():
        d["chart_lt_minus1_km2"] = d["depth_lt_-1_m_cells"] * scale**2/1e6
        d["not_all_chart_below_minus10_km2"] = (d["depth_lt_-1_m_cells"]-d["depth_lt_-10_m_cells"])*scale**2/1e6
    comparison = {}
    for level in crossings:
        raw_a = masks[f"beam{level}_nominal"] & primary
        raw_b = masks[f"beam{level}_wrong"] & primary
        n = int(np.count_nonzero(raw_a & raw_b))
        union = int(np.count_nonzero(raw_a | raw_b))
        comparison[level] = dict(intersection_cells=n,union_cells=union,jaccard=n/union if union else None)
    stats = dict(grid_m=scale, catalog_cells=int(len(cells)), chart_input_cells_inside_catalogue={str(d):int(np.count_nonzero(m))
                 for d,m in chart_masks.items()}, coarse_kinematic_candidates=int(len(evaluate)),
                 source_case_clock_max_path_change_m=clock_path_delta,
                 source_case_clock_max_look_change_deg=clock_angle_delta,
                 worst_ranging_cell_phase_power=worst_coherence,
                 primary_nominal_vs_wrong_beam=comparison, counts_and_areas=areas,
                 geoid_min_max_m=[float(u.min()),float(u.max())])
    rasters = {name:rle(cells,m & primary) for name,m in masks.items()}
    return stats,rasters


def run():
    data = load()
    calibrated = data["production"]
    wave = data["as_receipt_window"]
    addresses, address_receipt = address_trace(wave)
    grid, tile_receipts = data["geoid_tile"]
    raw, transform, chart_receipt = data["bathymetry"]
    polygon, burst, cmr_receipt = data["catalogue"]
    sweep, passes, beam_receipts = data["beam_table"]
    tide, tide_receipts = data["tide"]
    h = wave["header"]
    first = h["coarse_time"]-SOURCE.GPS_AT_EPOCH+h["fine_time"]
    centre = first + (1548-1)*h["pri"]/2
    times = wave["times"]
    if abs(times[0] - (first+808*h["pri"])) > 16e-6:
        raise ValueError("Stored 64-pulse window is not verifiably indexed from the first packet")
    position_check = undulation(grid,np.array([-3.947]),np.array([51.617]))[0]
    if not 50 < position_check < 56:
        raise ValueError("Wrong geoid interpolation in the registered domain")
    fs = HIST.FS
    n = round(fs*h["tx_pulse_length"])
    t = np.arange(n)/fs
    chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(n)
    rc, rd, signal = SWANSEA["compress"](wave["iq"],chirp)
    d = GEO.C/(2*fs)
    origin = GEO.C/2*(h["rank"]*h["pri"]+h["swst"]+calibrated["suppression"]
                       -calibrated["replica"]-calibrated["bias"]) + d*wave["first_column"]
    primary_tx = times-h["rank"]*h["pri"]
    alternate_tx = primary_tx-h["swst"]
    study_args = (polygon,(raw,transform),grid,calibrated,(origin,d,primary_tx,alternate_tx,times),passes,sweep,centre,rc.shape[1])
    speed = np.linalg.norm(calibrated["orbit"](np.mean(primary_tx),1))
    print("Source and native compress verification complete; starting grid", flush=True)
    stats = {}
    grids = {}
    for scale in (500,250):
        stats[scale], grids[scale] = raster(scale,*study_args)
        print(f"Completed {scale} m: {stats[scale]['counts_and_areas']['range']['chart_lt_minus1_km2']} km2",flush=True)
    receipts = (wave["receipts"]+wave["echoes"]+calibrated["receipts"]+tile_receipts
                +[chart_receipt,cmr_receipt,address_receipt]+beam_receipts+tide_receipts)
    record = dict(protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
                  acquisition=SOURCE.RAW, catalogued_burst=burst, rf_group=8, output_modes="parallel wire-clock and sea-height hypotheses",
                  pulse_azimuth_beam_addresses=addresses,
                  focused_catalogue_clock_offset_ms=wave["burst_clock_offset_ms"],
                  measured_start_stop_utc=[SOURCE.iso(times[0]),SOURCE.iso(times[-1])],
                  stored_row_start_stop_inclusive=[808,871], raw_cols=wave["echo_columns"],
                  measured_cplx_shape=list(wave["iq"].shape),range_compressed_shape=list(rc.shape),
                  finite_nonzero_cells=int(np.count_nonzero(rd)), numeric_verification=signal,
                  official_production_geometry=GEO.validate_geometry(calibrated),
                  azimuth_relative_gain_crossings_deg=passes, nominal_iw2_sweep_deg_s=sweep,
                  stored_array_nominal_beam_centre_utc=SOURCE.iso(centre),
                  relative_measured_scan=relative_scan(rc,times,h["pri"],speed,calibrated["carrier"],sweep),
                  phase_response_model="stationary, dB power threshold -3.0103 after removing best affine range/Doppler",
                  transmit_elapsed_offset_us=h["swst"]*1e6,
                  full_correlation_range_m=[origin,origin+d*(rc.shape[1]-1)],
                  guarded_range_m=[origin+d*GUARD_SAMPLES+GUARD_METRES,
                                   origin+d*(rc.shape[1]-1-GUARD_SAMPLES)-GUARD_METRES],
                  terrain=np_summary(raw,transform), independent_tide=tide, coverage=stats,
                  data_bytes=dict(total=sum(item["bytes"] for item in receipts),
                                  raw_echo=sum(item["bytes"] for item in wave["echoes"])),
                  simultaneous_independent_vessel_identity_labels=0, engineering_population_metrics_scored=False)
    write("summary.json",record)
    write("receipts.json",receipts)
    write("raster.json",dict(crs="EPSG:6933",chart_mask="all intersecting chart pixels below -1 m LAT",
                            registration="[j, [[first_i, exclusive_end_i], ...]]; lower-left is (i*scale,j*scale)",
                            scales=grids),pretty=False)


def np_summary(z, trans):
    return dict(shape=list(z.shape), bounds=list(CHART_BOUNDS), minimum_depth_m=float(np.nanmin(z)),
                maximum_height_m=float(np.nanmax(z)), raster_model_transform=trans.tolist(),
                chart_source="EMODnet mean bathymetry at chart LAT", zero_pixels=int(np.count_nonzero(z==0)))


def write(name, payload, pretty=True):
    if pretty:
        options = dict(indent=2, sort_keys=True)
    else:
        options = dict(separators=(",",":"), sort_keys=True)
    (HERE/name).write_text(json.dumps(payload,allow_nan=False,**options)+"\n",encoding="utf8")


if __name__ == "__main__":
    run()
