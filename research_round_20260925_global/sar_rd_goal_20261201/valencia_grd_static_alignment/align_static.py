"""Fit a tiny timing/range diagnostic using independent public fixed-feature labels."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
from scipy.stats import spearmanr
from shapely import contains_xy, make_valid
from shapely.geometry import Polygon

from bounded_cog import BoundedCog, GRD_CAP, PROBE_PREFIX_ALREADY_READ

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = ROOT / "valencia_port_ground_readout"
sys.path.insert(0, str(STATIC))
from static_readout import Reader, PARENT, geo, iq_replay, orbit_with_body_retry, sample, timed_packets

CHART = "https://sigapv.valenciaport.com/server/rest/services/Hosted/Edificio/FeatureServer/0/query"
PARAMS = {"f": "json", "where": "1=1", "geometry": "-0.365,39.42,-0.284,39.49", "geometryType": "esriGeometryEnvelope",
          "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "returnGeometry": "true", "outFields": "objectid",
          "outSR": 4326, "returnZ": "false", "resultRecordCount": 700, "orderByFields": "objectid ASC"}
LAG_FIT_M = (-320, -160, -80, 0, 80, 160, 320)
RANGE_NULL_M = (-500, -250, 250, 500)
TIME_NULL_S = (-.03, .03)
PHYSICAL_MARGIN = .05
HALF_WIDTH = .115
SEARCH_PX = 6


def fixed_buildings():
    for env in (True, False):
        try:
            with requests.Session() as s:
                s.trust_env = env
                with s.get(CHART, params=PARAMS, auth=lambda r: r, timeout=(5, 10), stream=True) as r:
                    r.raise_for_status()
                    data = r.raw.read(300000, decode_content=True)
            body = json.loads(data)
            if body["geometryType"] != "esriGeometryPolygon" or body.get("exceededTransferLimit"):
                raise ValueError("Do not use a subset of the fixed-feature reference chart")
            shapes = []
            for feature in body["features"]:
                parts = [make_valid(Polygon(ring)) for ring in feature["geometry"]["rings"] if len(ring) >= 4]
                parts = [part for part in parts if not part.is_empty and part.area > 0]
                if parts:
                    shapes.append(max(parts, key=lambda part: part.area))
            return shapes, len(body["features"]), len(data), sha256(data).hexdigest()
        except requests.RequestException:
            continue
    raise OSError("No complete anonymous published fixed infrastructure geometry")


def projection(cog):
    raster = cog.ties[:, :2]
    wgs84 = cog.ties[:, 3:5]
    wgs_to_pixel = LinearNDInterpolator(wgs84, raster, rescale=True)
    pixel_to_wgs = LinearNDInterpolator(raster, wgs84, rescale=True)
    return wgs_to_pixel, pixel_to_wgs


def raw_geometry(coords, orbit, sample_times, ref, config, aux):
    xyz = geo.ground_xyz(coords)
    x = orbit(sample_times)
    velocity = orbit(sample_times, 1)
    target = xyz[:, None, :] - x[None, :, :]
    distance = np.linalg.norm(target, axis=2)
    unit = velocity / np.linalg.norm(velocity, axis=1)[:, None]
    theta = np.rad2deg(np.arcsin(np.einsum("ijk,jk->ij", target, unit) / distance))
    mid = np.mean(ref["longest_interval_beam_codes"])
    mid_aperture = np.mean(ref["selected_actual_beam_code_start_end"])
    interval_pulses = np.diff(ref["longest_increasing_command_interval"])[0]
    dcode_dt = np.diff(ref["longest_interval_beam_codes"])[0] / (interval_pulses * config["pri_s"])
    steering = aux["azimuth_steering_rate_degrees_per_second"] * ((mid_aperture - mid) / dcode_dt + sample_times - sample_times.mean())
    distance_condition = np.max(abs(theta - steering[None, :]), axis=1) <= HALF_WIDTH - PHYSICAL_MARGIN
    first_lag, last_lag = ref["lag_bounds_predeclared"]
    lag = (distance - config["slant_origin_before_instrument_adjustments_m"]) / config["sample_spacing_m"]
    # Leave extra room for held-fit range and time perturbations without clipping the real window.
    offset_guard = 1000. / config["sample_spacing_m"]
    valid = distance_condition & (lag.min(axis=1) >= first_lag + offset_guard) & (lag.max(axis=1) <= last_lag - offset_guard)
    return valid


def candidate_pixels(shapes, cog, to_pixel, to_wgs, orbit, time, ref, config, aux):
    centers = np.asarray([polygon.representative_point().coords[0] for polygon in shapes])
    survivors = np.flatnonzero(raw_geometry(centers, orbit, time, ref, config, aux))
    center_pixels = to_pixel(centers[survivors])
    tile_candidates = {}
    for index, pixel in zip(survivors, center_pixels, strict=True):
        if not np.isfinite(pixel).all():
            continue
        x, y = np.rint(pixel).astype(int)
        if x < SEARCH_PX or y < SEARCH_PX or x + SEARCH_PX >= cog.shape[1] or y + SEARCH_PX >= cog.shape[0]:
            continue
        tile1 = cog.tiles_for(y - SEARCH_PX, x - SEARCH_PX)
        tile2 = cog.tiles_for(y + SEARCH_PX, x + SEARCH_PX)
        if tile1 == tile2:
            tile_candidates.setdefault(int(tile1), []).append((index, x, y))
    tested = []
    selected_tiles = []
    offset = np.arange(-SEARCH_PX, SEARCH_PX + 1)
    for tile, candidates in sorted(tile_candidates.items(), key=lambda q: (-len(q[1]), q[0])):
        if cog.used + cog.sizes[tile] + PROBE_PREFIX_ALREADY_READ > GRD_CAP:
            continue
        selected_tiles.append(tile)
        for i, x, y in candidates:
            cols, rows = np.meshgrid(x + offset, y + offset)
            xx, yy = cols.ravel(), rows.ravel()
            possible = to_wgs(np.column_stack((xx, yy)))
            dn = cog.read_points(yy, xx)
            # Choosing within a published building limits docked-ship contamination of bright feature selection.
            use = contains_xy(shapes[i], possible[:, 0], possible[:, 1]) & (dn > 0)
            floor = float(np.median(dn[dn > 0])) if np.any(dn > 0) else 0.
            if not use.any() or floor <= 0:
                continue
            k = np.argmax(np.where(use, dn, 0))
            contrast = 20 * np.log10(dn[k] / floor)
            if contrast >= 3.:
                tested.append((possible[k], float(contrast), dn[k]))
    if not tested:
        raise ValueError("No bright, robust, chart-contained GRD anchors")
    coords = np.asarray([q[0] for q in tested])
    angles_and_lags = raw_geometry(coords, orbit, time, ref, config, aux)
    selected = [point for point, keep in zip(tested, angles_and_lags, strict=True) if keep]
    if not selected:
        raise ValueError("No selected GRD peak survives the actual slow-time and raw-lag bounds")
    return selected, {"coverage_eligible_building_representatives": len(survivors), "candidate_primary_tiles": sorted(tile_candidates),
                      "read_primary_tiles": selected_tiles, "nominal_ground_candidate_count": len(selected)}


def split(anchors):
    # Geographic separation before scoring. The medoid split axis is true north, excluding a fixed buffer.
    points = np.stack([x[0] for x in anchors])
    crossing = np.median(points[:, 1])
    margin = 100. / 111000
    fit = points[:, 1] < crossing - margin
    held = points[:, 1] > crossing + margin
    if min(np.count_nonzero(fit), np.count_nonzero(held)) < 5:
        raise ValueError("Not enough separated held-out static GRD building anchors")
    return points, fit, held


def scores(geo_range, rd, cfg, aux, ref, shift, pref, conj=False):
    lag = (geo_range + shift - cfg["slant_origin_before_instrument_adjustments_m"]) / cfg["sample_spacing_m"] - ref["lag_bounds_predeclared"][0]
    iq = sample(rd, lag)
    phase = pref.conj() if conj else pref
    w = np.hanning(32)[None, :]
    return abs(np.sum(w * iq * phase, axis=1))**2 / w.sum()**2, np.sum(w * abs(iq)**2, axis=1) / w.sum()


def evaluate(orbit, times, coord, rd, cfg, aux, ref, fit, held, grdb):
    xyz = geo.ground_xyz(coord)
    delay_hypotheses = np.array([-1., 0., 1.]) * cfg["rank"] * cfg["pri_s"] / 2
    wavenumber = 4 * np.pi * aux["radar_frequency_hz"] / geo.C
    fit_scores = []
    surfaces = {}
    epsilon = 1e-20
    for t in delay_hypotheses:
        d = np.linalg.norm(xyz[:, None, :] - orbit(times + t), axis=2)
        phase = np.exp(1j * wavenumber * (d - d[:, :1]))
        for shift in LAG_FIT_M:
            observed, raw = scores(d, rd, cfg, aux, ref, shift, phase)
            controls = [scores(d, rd, cfg, aux, ref, shift + delta, phase) for delta in RANGE_NULL_M]
            coherent = 10 * np.log10((observed + epsilon) / (np.median([pair[0] for pair in controls], axis=0) + epsilon))
            incoherent = 10 * np.log10((raw + epsilon) / (np.median([pair[1] for pair in controls], axis=0) + epsilon))
            fit_scores.append((float(np.median(coherent[fit])), t, shift))
            surfaces[t, shift] = coherent, incoherent
    selected_fit, clock, shift = max(fit_scores, key=lambda item: (item[0], -abs(item[1]), -abs(item[2])))
    ch, ih = surfaces[clock, shift]
    dc = np.linalg.norm(xyz[:, None, :] - orbit(times + clock), axis=2)
    phase = np.exp(1j * wavenumber * (dc - dc[:, :1]))
    fitted, _ = scores(dc, rd, cfg, aux, ref, shift, phase)
    anti, _ = scores(dc, rd, cfg, aux, ref, shift, phase, conj=True)
    delta_time = []
    for t in TIME_NULL_S:
        xr = np.linalg.norm(xyz[:, None, :] - orbit(times + clock + t), axis=2)
        xd = np.exp(1j * wavenumber * (xr - xr[:, :1]))
        null, _ = scores(xr, rd, cfg, aux, ref, shift, xd)
        delta_time.append(float(np.median(10 * np.log10((fitted[held] + epsilon) / (null[held] + epsilon)))))
    baseline_clock = np.linalg.norm(xyz[:, None, :] - orbit(times), axis=2)
    half_rank = np.linalg.norm(xyz[:, None, :] - orbit(times + delay_hypotheses[2]), axis=2)
    phase_baseline = baseline_clock - baseline_clock[:, :1]
    phase_change = half_rank - half_rank[:, :1] - phase_baseline
    corr = spearmanr(grdb[held], 10 * np.log10(fitted[held] + epsilon)).statistic
    return {"selected_range_origin_alternative_m": shift, "selected_clock_alternative_s": clock,
            "fixed_range_hypotheses_m": list(LAG_FIT_M), "fixed_clock_hypotheses_s": delay_hypotheses.tolist(),
            "fit_median_coherent_contrast_db": selected_fit,
            "held_coherent_contrast_db_median": float(np.median(ch[held])),
            "held_coherent_contrast_positive_count": int(np.count_nonzero(ch[held] > 0)),
            "held_incoherent_power_contrast_db_median": float(np.median(ih[held])),
            "held_coherent_vs_conjugate_db_median": float(np.median(10*np.log10((fitted[held] + epsilon)/(anti[held]+epsilon)))),
            "held_vs_fixed_azimuth_time_null_db_medians": delta_time, "time_null_offsets_s": list(TIME_NULL_S),
            "held_zero_range_and_zero_clock_median_coherent_contrast_db": float(np.median(surfaces[0., 0][0][held])),
            "held_grd_brightness_vs_coherent_power_rank_correlation": float(corr) if np.isfinite(corr) else None,
            "maximum_relative_phase_change_across_window_for_half_rank_timing_shift_rad": float(abs(phase_change).max() * wavenumber)}


def run():
    base = (PARENT / "target_window.json").read_bytes()
    ref = json.loads(base)
    prior = ROOT / "valencia_rd_footprint"
    cfg = json.loads((prior / "footprint.json").read_bytes())["groups"]["8"]
    aux = json.loads((prior / "ancillary.json").read_bytes())
    grd = json.loads((STATIC / "grd_annotation.json").read_bytes())
    cog = BoundedCog(grd["same_take_vh_cog_url"])
    with ThreadPoolExecutor(3) as pool:
        ort = pool.submit(orbit_with_body_retry)
        chart = pool.submit(fixed_buildings)
        cog.header()
        shapes, queried, chart_bytes, digest = chart.result()
        orbit, precise = ort.result()
    reader = Reader()
    pulses = timed_packets(reader, ref, cfg)
    time = np.array([(geo.time_utc(x) - geo.TARGET).total_seconds() for x in pulses])
    to_pixel, to_wgs = projection(cog)
    features, preflight = candidate_pixels(shapes, cog, to_pixel, to_wgs, orbit, time, ref, cfg, aux)
    coord, train, held = split(features)
    print("preflight", preflight, "fit", int(train.sum()), "held", int(held.sum()), "GRD bytes", cog.used, flush=True)
    result = dict(state="geometry_and_grd_selected_before_raw_read", source_target_sha256=sha256(base).hexdigest(),
                  fixed_chart_source=CHART, fixed_chart_query_bytes=chart_bytes, fixed_chart_response_sha256=digest,
                  fixed_chart_records=queried, fixed_chart_historical_snapshot_verified=False, **preflight,
                  fit_count=int(train.sum()), held_count=int(held.sum()), omitted_spatial_buffer_count=int((~(train | held)).sum()),
                  grd_bytes_this_program=cog.used, previous_grd_header_probe_bytes=PROBE_PREFIX_ALREADY_READ,
                  grd_byte_cap=GRD_CAP, grd_cog_header_sha256=cog.prefix_sha256, public_pulse_and_orbit_bytes=reader.used + precise["bytes"],
                  native_science_bytes=0, actual_scored_area_km2=None, actual_calibrated_search_area_km2=None, ais_read=False)
    path = HERE / "alignment.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
    rd, waveform = iq_replay(ref, cfg, pulses)
    dn = np.array([a[2] for a in features])
    result.update(evaluate(orbit, time, coord, rd, cfg, aux, ref, train, held, dn), native_science_bytes=waveform,
                  state="actual_fixed_grd_selected_alignment_diagnostic_complete")
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    print(result, flush=True)


if __name__ == "__main__":
    run()
