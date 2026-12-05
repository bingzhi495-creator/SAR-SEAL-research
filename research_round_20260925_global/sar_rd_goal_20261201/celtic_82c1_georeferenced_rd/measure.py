"""Georeference measured 82C1 apertures. No detector, vessel input or signal retention."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from shapely.geometry import Point, box, shape
from shapely.ops import transform, unary_union

import public_inputs as sources


C = 299792458.0
A = 6378137.0
E2 = 0.0066943799901413165
E = np.sqrt(E2)
K = np.cos(np.pi / 6) / np.sqrt(1 - E2 / 4)
FS = 4 * 37.53472224e6 * 3 / 7
POINTING = (-.05, 0., .05)
COAST_GUARD_M = 350
RANGE_GUARD_M = 50
SCALES = (500, 250)


def authalic(phi):
    s = np.sin(phi)
    return (1-E2) * (s / (1-E2*s*s) - np.log((1-E*s)/(1+E*s)) / (2*E))


def equal_area(lon, lat, z=None):
    return A * K * np.deg2rad(lon), A * authalic(np.deg2rad(lat)) / (2*K)


def inverse(x, y):
    k = 2 * K * y / A
    phi = np.arcsin(k / 2)
    for _ in range(5):
        phi -= (authalic(phi) - k) / (2*(1-E2)*np.cos(phi)/(1-E2*np.sin(phi)**2)**2)
    return np.rad2deg(x / (A * K)), np.rad2deg(phi)


def xyz(lon, lat, height=0.):
    lo = np.deg2rad(lon)
    la = np.deg2rad(lat)
    n = A / np.sqrt(1 - E2*np.sin(la)**2)
    return np.stack(((n + height)*np.cos(la)*np.cos(lo), (n + height)*np.cos(la)*np.sin(lo),
                     (n*(1-E2)+height)*np.sin(la)), axis=-1)


def evidence(values):
    values = np.asarray(values)
    return dict(n=len(values), signed_median=float(np.median(values)),
                abs_p95=float(np.quantile(abs(values), .95)), abs_max=float(np.max(abs(values))))


def validate_geometry(source):
    orbit = source["orbit"]
    grd = source["grd"]
    states = []
    dr = []
    dt = []
    for i in grd.findall(".//orbitList/orbit"):
        t = sources.sec(i.findtext("time"))
        recorded = np.array([float(i.findtext("position/" + c)) for c in "xyz"])
        states.append(float(np.linalg.norm(orbit(t)-recorded)))
    for g in grd.findall(".//geolocationGridPoint"):
        t = sources.sec(g.findtext("azimuthTime"))
        point = xyz(*(float(g.findtext(k)) for k in ("longitude", "latitude", "height")))
        r = C * float(g.findtext("slantRangeTime")) / 2
        dr.append(np.linalg.norm(orbit(t) - point) - r)
        exact = brentq(lambda u: (orbit(u) - point) @ orbit(u, 1), t - .3, t + .3)
        dt.append((exact - t)*1000)
    if len(states) != 17 or len(dr) != 210 or max(states) > 25 or np.max(abs(np.asarray(dr))) > 25 or np.max(abs(np.asarray(dt))) > 5:
        raise ValueError("Precise orbit/geolocation check does not meet the proposed water-grid accuracy")
    return dict(precise_orbit_minus_l1_states_m=evidence(states), precise_orbit_minus_grd_range_m=evidence(dr),
                rigorous_zero_doppler_minus_grd_ms=evidence(dt), annotation_orbit_source=grd.findtext(".//orbitSource"))


def crossings(a, gains, db):
    peak = int(np.argmax(gains))
    level = gains[peak] - db
    lo = next(i for i in range(peak-1,-1,-1) if gains[i] < level)
    hi = next(i for i in range(peak+1,len(a)) if gains[i] < level)
    return (float(np.interp(level, gains[lo:lo+2], a[lo:lo+2])),
            float(np.interp(level, gains[hi-1:hi+1][::-1], a[hi-1:hi+1][::-1])))


def prepare(window, source):
    h = window["header"]
    p = h["tx_pulse_length"]
    n = round(FS*p)
    t = np.arange(n) / FS
    tx = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t)) / np.sqrt(n)
    iq = window["iq"].astype(np.complex128)
    rc = fftconvolve(iq, tx[None, ::-1].conj(), axes=1, mode="valid")
    win = rc * np.hanning(len(rc))[:, None]
    rd = np.fft.fftshift(np.fft.fft(win, axis=0, norm="ortho"), axes=0)
    direct = max(abs(rc[i,j]-np.vdot(tx, iq[i,j:j+n])) for i,j in ((0,0),(17,512),(63,rc.shape[1]-1))) / np.max(abs(rc))
    norm_error = abs(np.sum(abs(win)**2)-np.sum(abs(rd)**2))/np.sum(abs(win)**2)
    if not np.isfinite(rd).all() or not np.any(abs(rd)>0) or direct > 1e-11 or norm_error > 1e-11:
        raise ValueError("Measured range/Doppler processing verification failed")
    rd_bins = rc.shape[1]
    l0 = h["rank"]*h["pri"]+h["swst"]
    corr = source["suppression"] - source["replica"] - source["bias"]
    slices = [np.arange(lo, lo+rd_bins//8) for lo in np.linspace(0, rd_bins-rd_bins//8, 8, dtype=int)]
    lag_products = [np.sum(rc[1:,sel] * rc[:-1,sel].conj()) for sel in slices]
    prf = 1/h["pri"]
    centroid = (np.angle(lag_products) * prf / (2*np.pi)).tolist()
    coh = [abs(v) / np.sqrt(np.sum(abs(rc[1:,s])**2)*np.sum(abs(rc[:-1,s])**2)) for v,s in zip(lag_products,slices,strict=True)]
    beam = [v for v in window["beam_codes"] if v is not None]
    sample_spacing = C / (2 * FS)
    lo_idx = window["first_col"] + 1
    hi_idx = window["first_col"] + rd_bins - 2
    interp_guard = (float(lo_idx*sample_spacing), float(hi_idx*sample_spacing))
    raw_times = window["time"]
    clock_err = np.max(abs(np.diff(raw_times) - h["pri"]))
    return dict(group=window["group"], row_chunk=window["row_chunk"], row_range=window["row_range"],
                columns=window["columns"], time=raw_times, center_timing=window["last_first_mid"],
                head_origin=l0, delay=corr, nominal_r0=C*(l0+corr)/2,
                r0=C*l0/2, range_axis=interp_guard, freq_step=prf/len(raw_times), prf=prf,
                tx_time=raw_times-h["rank"]*h["pri"], alternate_tx_time=raw_times-l0,
                processing=dict(raw_shape=list(iq.shape), rd_shape=list(rd.shape), rd_finite_nonzero=int(np.count_nonzero(rd)),
                                reference_chirp_samples=n, max_direct_range_error=float(direct),
                                parseval_error=float(norm_error), max_clock_step_delta_us=float(clock_err*1e6),
                                first_last_beam_address=[int(beam[0]),int(beam[-1])] if beam else [],
                                band_folded_centroid_hz=centroid, band_lag_coherence=[float(k) for k in coh]))


def two_way(orbit, target, transmit):
    send = orbit(transmit)
    point = target[..., None, :]
    dist_tx = np.linalg.norm(point-send, axis=-1)
    recv_time = transmit + 2*dist_tx/C
    for _ in range(4):
        recv = orbit(recv_time)
        dist_rx = np.linalg.norm(point-recv, axis=-1)
        path = (dist_tx + dist_rx)/2
        new_time = transmit + 2*path/C
        closure = np.max(abs(new_time-recv_time))
        recv_time = new_time
    if closure > 2e-13 or not np.isfinite(path).all():
        raise ValueError("Precise orbit two-way light-time did not close")
    mid = (transmit + recv_time)/2
    direction = orbit(mid, 1)
    back = point - (recv + send)/2
    dot = np.sum(back*direction, axis=-1)
    cosine = dot/(np.linalg.norm(back, axis=-1)*np.linalg.norm(direction, axis=-1))
    angle = np.rad2deg(np.arcsin(np.clip(cosine, -1, 1)))
    return path, angle


def load_ocean(path, bounds):
    if path is None:
        body, receipt = sources.read(sources.OCEAN_GIT, 10_200_000, class_="cartographic")
    else:
        if path.stat().st_size > 10_200_000:
            raise ValueError("Unexpected input sea-mask byte size")
        body = path.read_bytes()
        receipt = dict(url=sources.OCEAN_GIT, data_class="cartographic", bytes=len(body), sha256=sha256(body).hexdigest())
    if sha256(body).hexdigest() != sources.OCEAN_SHA:
        raise ValueError("Wrong fixed-version sea-mask digest")
    clip = box(*bounds).buffer(.025)
    polygons = []
    for f in json.loads(body)["features"]:
        polygon = shape(f["geometry"])
        if box(*polygon.bounds).intersects(clip):
            polygons.append(shapely.make_valid(polygon).intersection(clip))
    ocean = transform(equal_area, shapely.segmentize(unary_union(polygons), .01)).buffer(-COAST_GUARD_M)
    return ocean, receipt


def grid(poly, ocean, step):
    geo = transform(equal_area, shapely.segmentize(poly, .01))
    common = geo.intersection(ocean)
    x0,y0,x1,y1 = (np.array(common.bounds) / step).astype(int)
    ix, iy = np.meshgrid(np.arange(x0-1,x1+2),np.arange(y0-1,y1+2))
    i, j = ix.ravel(), iy.ravel()
    px, py = i*step, j*step
    cells = shapely.box(px, py, px+step, py+step)
    shapely.prepare(common)
    ok = shapely.covers(common, cells)
    return np.c_[i[ok],j[ok]]


def support(cells, step, w, s, passes):
    coordinates = cells*step
    corners_x = coordinates[:,0,None] + np.array([0,0,step,step])[None,:]
    corners_y = coordinates[:,1,None] + np.array([0,step,0,step])[None,:]
    points = xyz(*inverse(corners_x,corners_y))
    orbit = s["orbit"]
    mid_range = np.linalg.norm(points - orbit(np.mean(w["time"])), axis=-1)
    lo, hi = w["range_axis"]
    cover = (mid_range.min(axis=1) > w["nominal_r0"]+lo-850) & (mid_range.max(axis=1) < w["nominal_r0"]+hi+850)
    masks = {name: np.zeros(len(cells), dtype=bool) for name in ("header_only_range", "delay_calibrated_range", "range_robust", "zero_doppler_time")}
    for cutoff in (3, 6):
        masks.update({f"beam{cutoff}_{off:+.2f}":np.zeros(len(cells), dtype=bool) for off in POINTING})
        masks[f"beam{cutoff}_all_offsets"] = np.zeros(len(cells), dtype=bool)
    largest_clock_effect = 0.
    for ids in np.array_split(np.flatnonzero(cover), max(1,1+np.count_nonzero(cover)//360)):
        if not len(ids):
            continue
        measured, alpha = two_way(orbit, points[ids], w["tx_time"])
        alternate, alpha_alternate = two_way(orbit, points[ids], w["alternate_tx_time"])
        largest_clock_effect = max(largest_clock_effect, np.max(abs(measured-alternate)))
        inner = measured.min(axis=(1,2))
        outer = measured.max(axis=(1,2))
        for key,r0 in (("header_only_range",w["r0"]),("delay_calibrated_range", w["nominal_r0"])):
            masks[key][ids] = (inner > lo+r0) & (outer < hi+r0)
        true_lo = np.minimum(inner, alternate.min(axis=(1,2)))
        true_hi = np.maximum(outer, alternate.max(axis=(1,2)))
        robust = (true_lo > lo+w["nominal_r0"]+RANGE_GUARD_M) & (true_hi < hi+w["nominal_r0"]-RANGE_GUARD_M)
        masks["range_robust"][ids] = robust
        zero = (alpha[...,0] >= 0).all(axis=1) & (alpha[...,-1] <= 0).all(axis=1)
        masks["zero_doppler_time"][ids] = robust & zero
        center = s["sweep"]*(w["time"]-w["center_timing"])
        relative = alpha-center
        other_relative = alpha_alternate-center
        left = np.minimum(relative.min(axis=(1,2)), other_relative.min(axis=(1,2)))
        right = np.maximum(relative.max(axis=(1,2)), other_relative.max(axis=(1,2)))
        for cutoff in (3,6):
            bound_lo,bound_hi = passes[cutoff]
            common = robust.copy()
            for off in POINTING:
                selected = robust & (left-off>=bound_lo) & (right-off<=bound_hi)
                common &= selected
                masks[f"beam{cutoff}_{off:+.2f}"][ids] = selected
            masks[f"beam{cutoff}_all_offsets"][ids] = common
    inventory = {a: {tuple(v) for v in cells[b]} for a,b in masks.items()}
    count = {k:len(v) for k,v in inventory.items()}
    return inventory, dict(area_km2={k:len(v)*step**2/1e6 for k,v in inventory.items()},
                           cells=count, candidate_water_cells=len(cells),
                           max_sample_range_difference_between_clock_hypotheses_m=float(largest_clock_effect))


def centroid_change(a,b,source):
    a0 = np.array(a["processing"]["band_folded_centroid_hz"])
    b0 = np.array(b["processing"]["band_folded_centroid_hz"])
    dt = np.mean(b["time"])-np.mean(a["time"])
    prf = a["prf"]
    shift = (b0-a0+prf/2)%prf - prf/2
    speed = np.linalg.norm(source["orbit"](.5*(np.mean(b["time"])+np.mean(a["time"])),1))
    expected = 2*speed/(C/source["carrier"])*np.deg2rad(source["sweep"])*dt
    return dict(absolute_nominal_slope_hz_s=float(expected/dt), center_separation_s=float(dt),
                expected_abs_frequency_change_hz=float(expected), measured_wrapped_changes_hz=shift.tolist(),
                measured_signed_median_change_hz=float(np.median(shift)),
                measured_absolute_median_change_hz=float(np.median(abs(shift))))


def summary(window):
    t = window["time"]
    lo,hi = window["range_axis"]
    return dict(group=window["group"], row_chunk=window["row_chunk"], row_range=window["row_range"],
                columns=window["columns"], first_last_utc=[sources.iso(t[0]), sources.iso(t[-1])],
                prf_hz=window["prf"], doppler_bin_spacing_hz=window["freq_step"],
                valid_slant_range_interval_m=[window["nominal_r0"]+lo,window["nominal_r0"]+hi],
                processing=window["processing"])


def study(ocean_path):
    with ThreadPoolExecutor(max_workers=3) as pool:
        a = pool.submit(sources.production)
        reads = list(pool.map(sources.read_group, sources.GROUPS))
        production = a.result()
    georef = validate_geometry(production)
    beam = {db:crossings(production["cal_angle"], production["cal_gain"],db) for db in (3,6)}
    sets = {v["group"]: [prepare(w,production) for w in v["windows"]] for v in reads}
    pb = unary_union([r["footprint"] for r in reads]).bounds
    ocean, ocean_receipt = load_ocean(ocean_path,pb)
    acc = []
    checks = production["receipts"] + sum((r["receipts"] for r in reads),[]) + [ocean_receipt]
    wave = sum(v["bytes"] for v in checks if v["data_class"] == "echo")
    if wave > 6_000_000:
        raise ValueError("Measured-waveform total exceeded plan")
    for scale in SCALES:
        entries = []
        area = []
        for r in reads:
            ces = grid(r["footprint"],ocean,scale)
            for win in sets[r["group"]]:
                result, rollup = support(ces,scale,win,production,beam)
                entries.append(result)
                area.append(summary(win) | rollup)
        kinds = entries[0].keys()
        cell_area = scale**2/1e6
        union = {k:len(set.union(*(result[k] for result in entries)))*cell_area for k in kinds}
        intersection = {k:len(entries[0][k] & entries[1][k])*cell_area for k in kinds}
        # The fixed sites came from a separate public-source audit after the sampling protocol.
        sites = {"South Pembrokeshire nominal site":(-5-13/60-49/3600, 51+27/60+22/3600),
                 "Scarweather nominal site":(-3-56/60,51+26/60)}
        sites_status = {}
        for name,(lon,lat) in sites.items():
            gx,gy=equal_area(lon,lat)
            cell=(int(np.floor(gx/scale)),int(np.floor(gy/scale)))
            sites_status[name]={"cmr_any": any(r["footprint"].covers(Point(lon,lat)) for r in reads),
                                "range_robust_any":any(cell in result["range_robust"] for result in entries),
                                "beam3_all_offsets_any":any(cell in result["beam3_all_offsets"] for result in entries)}
        acc.append(dict(grid_spacing_m=scale, windows=area, across_three_win_union_km2=union,
                        shared_two_group25_windows_km2=intersection, independent_fixed_site_geometry=sites_status))
    rad0 = sets[25][0]
    return dict(exact_raw_product=sources.RAW, production_lineage=production["lineage"],
                range_azimuth=dict(fs_hz=FS, sample_spacing_m=C/(2*FS), swst_bias_s=production["bias"],
                                   suppression_s=production["suppression"], replica_delay_s=production["replica"],
                                   production_delta_s=rad0["delay"], production_delta_m=C*rad0["delay"]/2,
                                   production_beam_intervals_deg=beam, production_sweep_deg_s=production["sweep"],
                                   legacy_tx_latch_field_present=production["exact_txlatch_public"],
                                   ipp_bistatic_method=production["bistatic"], range_guard_m=RANGE_GUARD_M,
                                   coastal_inward_guard_projected_m=COAST_GUARD_M),
                source_groups=[dict(group=r["group"], cmr=r["cmr"], raw_first_pulse_utc=sources.iso(r["raw_start"]),
                                    cmr_first_timing_diff_ms=1000*abs(r["raw_start"]-r["cmr_start"]),
                                    echo_shape=r["shape"], chunk_shape=r["chunk"]) for r in reads],
                precise_geolocation_validation=georef, group25_empirical_azimuth=centroid_change(*sets[25],production),
                geometry=acc, receipts=checks, actual_echo_application_bytes=wave,
                remote_application_bytes=sum(v["bytes"] for v in checks if "http" in v),
                flags=dict(iq_or_rd_saved=False, independent_complete_ship_reference=False,
                           absolute_electronic_pointing_calibrated=False, conditional_search_support_measured=True,
                           formal_search_sea_area_km2=None, formal_detection_scores=None))


def light_time_test():
    target_distance = 700000.
    velocity = 1000.
    def position(t, derivative=0):
        t = np.asarray(t)
        zeros = np.zeros_like(t)
        radial = np.full_like(t,velocity) if derivative else target_distance+velocity*t
        return np.stack((zeros,zeros,radial),axis=-1)
    measured, angle=two_way(position,np.array([[[0.,0.,0.]]]),np.array([0.,1.]))
    closed_form = (target_distance + velocity * np.array([0.,1.])) / (1 - velocity/C)
    if np.max(abs(measured-closed_form)) > 3e-10 or not np.array_equal(angle, np.full_like(angle, -90.)):
        raise ValueError("Uniform radial-motion propagation check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--ocean",type=Path)
    args=parser.parse_args()
    light_time_test()
    values=study(args.ocean)
    with args.output.open("x",encoding="utf8",newline="\n") as out:
        out.write(json.dumps(values,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(dict(echo_bytes=values["actual_echo_application_bytes"],delay_m=values["range_azimuth"]["production_delta_m"],
                          areas=[v["across_three_win_union_km2"] for v in values["geometry"]]),indent=2))


if __name__ == "__main__":
    main()
