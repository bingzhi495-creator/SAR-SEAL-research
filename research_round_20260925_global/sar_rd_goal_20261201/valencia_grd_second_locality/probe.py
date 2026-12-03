"""Apply one frozen Valencia range/time hypothesis to a disjoint GRD and raw block."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from shapely import contains_xy, intersects_xy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT / "valencia_grd_static_alignment"
sys.path.insert(0, str(PREVIOUS))

import align_static as a
from bounded_cog import BoundedCog, GRD_CAP, PROBE_PREFIX_ALREADY_READ
import target_window as target

TILE = 47
PREVIOUS_TILE = 73
FIRST_PULSE = 284
N_PULSES = 32
RAW_ROW = 3
RAW_COLUMNS = (3, 4, 5)
PREVIOUS_RAW_ROW = 4
RANGE_SHIFT_M = -80.
CLOCK_SHIFT_S = .0029659204426285375
MIN_SEPARATION_M = 100.
MIN_CONTROL_COUNT = 6
RANGE_MARGINS_M = (-500., -250., 250., 500.)
TIME_MARGINS_S = (-.03, .03)


def source_file(directory, filename):
    raw = (ROOT / directory / filename).read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def utc(packet):
    return a.geo.time_utc(packet).astimezone(timezone.utc).isoformat()


def support(orbit, cfg, aux, data, catalog):
    packets, (height, width), address, contiguous, times, _ = data
    first, last = FIRST_PULSE, FIRST_PULSE + N_PULSES - 1
    if (first // height != RAW_ROW or last // height != RAW_ROW or RAW_ROW == PREVIOUS_RAW_ROW
            or first < max(contiguous[0], cfg['rank']) or last > contiguous[-1]):
        raise ValueError("Locked pulses fall outside a disjoint stable slow-time chunk")
    if width != cfg['chunk_width']:
        raise ValueError("Published range-chunk width changed")
    n = len(RAW_COLUMNS) * width - cfg["range_chirp_samples"] + 1
    lag_start = RAW_COLUMNS[0] * width
    ref = dict(selected_actual_pulse_indices=[first, last], storage_slow_time_chunk=RAW_ROW,
               selected_actual_beam_code_start_end=[int(address[i]) for i in (first, last)],
               longest_increasing_command_interval=[int(contiguous[0]), int(contiguous[-1])],
               longest_interval_beam_codes=[int(address[i]) for i in (contiguous[0], contiguous[-1])],
               lag_bounds_predeclared=[lag_start, lag_start + n - 1], native_rd_shape=[N_PULSES, n])
    time = times[first:last + 1]
    return ref, packets[first:last+1], time, catalog[cfg["previous_asf_id"]]


def chart_controls(shapes, cog, orbit, time, ref, cfg, aux, polygon):
    to_pixel, to_wgs = a.projection(cog)
    centers = np.asarray([building.representative_point().coords[0] for building in shapes])
    pix = to_pixel(centers)
    finite = np.isfinite(pix).all(axis=1)
    index = np.flatnonzero(finite)
    xy = np.rint(pix[finite]).astype(int)
    x, y = xy.T
    offset = a.SEARCH_PX
    same_tile = ((cog.tiles_for(y-offset, x-offset) == TILE)
                 & (cog.tiles_for(y+offset, x+offset) == TILE))
    index = index[same_tile]
    xy = xy[same_tile]
    chart_count = len(index)
    ctr = centers[index]
    supported = (a.raw_geometry(ctr, orbit, time, ref, cfg, aux)
                 & intersects_xy(polygon, ctr[:, 0], ctr[:, 1]))
    controls = []
    for object_index, (x, y) in zip(index[supported], xy[supported], strict=True):
        grid = np.arange(-offset, offset+1)
        cols, rows = np.meshgrid(x+grid, y+grid)
        cols, rows = cols.ravel(), rows.ravel()
        points = to_wgs(np.column_stack((cols, rows)))
        dn = cog.read_points(rows, cols)
        pass_chart = contains_xy(shapes[object_index], points[:, 0], points[:, 1]) & (dn > 0)
        if not pass_chart.any():
            continue
        k = np.argmax(np.where(pass_chart, dn, 0))
        contrast = float(20*np.log10(dn[k]/np.median(dn[dn > 0])))
        if contrast >= 3.:
            controls.append((points[k], contrast))
    points = np.array([q[0] for q in controls]).reshape(-1, 2)
    geographic_mask = (a.raw_geometry(points, orbit, time, ref, cfg, aux)
                       & intersects_xy(polygon, points[:, 0], points[:, 1]))
    eligible = [item for item, good in zip(controls, geographic_mask, strict=True) if good]
    separated = []
    ecef = []
    for point, contrast in sorted(eligible, key=lambda item: (item[0][1], item[0][0])):
        xyz = a.geo.ground_xyz(np.asarray([point]))[0]
        if all(np.linalg.norm(xyz-seen) >= MIN_SEPARATION_M for seen in ecef):
            separated.append((point, contrast))
            ecef.append(xyz)
    coords = np.asarray([q[0] for q in separated]).reshape(-1, 2)
    return coords, dict(chart_buildings_with_full_patch_in_tile=chart_count,
                        in_nominal_beam_and_Burst_geometry=int(supported.sum()),
                        independent_grd_minimum_peak_contrast_db=3.,
                        raw_support_bright_fixed_features_before_separation=len(eligible),
                        minimum_feature_separation_m=MIN_SEPARATION_M,
                        locked_control_count=len(coords), anchor_set_sha256=sha256(coords.astype('<f8').tobytes()).hexdigest(),
                        locked_control_grd_contrast_db_median=(float(np.median([q[1] for q in separated]))
                                                               if separated else None))


def stock_sizes(reader):
    stock = reader.json(f"{target.LISTING}{a.geo.PRODUCT}/burst_8/echo/c?recursive=true&limit=200", 128000)
    chosen = {int(q['path'].split('/')[-1]): int(q['size']) for q in stock if q['type'] == 'file'
              and int(q['path'].split('/')[-2]) == RAW_ROW and int(q['path'].split('/')[-1]) in RAW_COLUMNS}
    if set(chosen) != set(RAW_COLUMNS) or sum(chosen.values()) > target.CAP:
        raise ValueError("Disjoint waveform objects fail the exact 2 MiB inventory limit")
    return dict(sorted(chosen.items()))


def fixed_evaluation(orbit, time, coords, rd, cfg, aux, ref):
    xyz = a.geo.ground_xyz(coords)
    wavenumber = 4*np.pi*aux['radar_frequency_hz']/a.geo.C
    epsilon = 1e-20

    def contrast(observed, null):
        return 10*np.log10((observed+epsilon)/(null+epsilon))

    def read(clock, shift, conjugate=False):
        ranges = np.linalg.norm(xyz[:, None, :]-orbit(time+clock), axis=2)
        lags = (ranges+shift-cfg["slant_origin_before_instrument_adjustments_m"])/cfg["sample_spacing_m"]
        lower, upper = ref["lag_bounds_predeclared"]
        if not (lags.min() >= lower and lags.max() < upper):
            raise ValueError("A fixed geometric hypothesis leaves exact interpolation support")
        phase = np.exp(1j*wavenumber*(ranges-ranges[:, :1]))
        return a.scores(ranges, rd, cfg, aux, ref, shift, phase, conj=conjugate)

    signal, incoherent = read(CLOCK_SHIFT_S, RANGE_SHIFT_M)
    a_null, i_null = np.median([read(CLOCK_SHIFT_S, RANGE_SHIFT_M+off) for off in RANGE_MARGINS_M], axis=0)
    combined = contrast(signal, a_null)
    no_shift_signal, _ = read(0., 0.)
    no_shift_null, _ = np.median([read(0., off) for off in RANGE_MARGINS_M], axis=0)
    no_shift = contrast(no_shift_signal, no_shift_null)
    range_only, _ = read(0., RANGE_SHIFT_M)
    clock_only, _ = read(CLOCK_SHIFT_S, 0.)
    return dict(fixed_median_coherent_vs_range_null_db=float(np.median(combined)),
                fixed_positive_control_count=int((combined > 0.).sum()),
                fixed_median_incoherent_vs_range_null_db=float(np.median(contrast(incoherent, i_null))),
                fixed_vs_conjugate_db_median=float(np.median(contrast(signal, read(CLOCK_SHIFT_S, RANGE_SHIFT_M, True)[0]))),
                fixed_vs_azimuth_time_control_db_medians={
                    str(off): float(np.median(contrast(signal, read(CLOCK_SHIFT_S+off, RANGE_SHIFT_M)[0])))
                    for off in TIME_MARGINS_S},
                nominal_zero_shift_vs_own_range_null_db_median=float(np.median(no_shift)),
                fixed_contrast_minus_nominal_contrast_db_p10_p50_p90=np.quantile(combined-no_shift, [.1, .5, .9]).tolist(),
                fixed_vs_zero_shift_raw_power_db_median=float(np.median(contrast(signal, no_shift_signal))),
                fixed_vs_range_only_raw_power_db_median=float(np.median(contrast(signal, range_only))),
                fixed_vs_clock_only_raw_power_db_median=float(np.median(contrast(signal, clock_only))))


def run():
    predecessor, prior_digest = source_file("valencia_grd_static_alignment", "alignment.json")
    if (predecessor["selected_range_origin_alternative_m"] != RANGE_SHIFT_M
            or predecessor["selected_clock_alternative_s"] != CLOCK_SHIFT_S
            or predecessor["read_primary_tiles"] != [PREVIOUS_TILE]):
        raise ValueError("Fixed test boundaries no longer agree with released predecessor")
    cfg = source_file("valencia_rd_footprint", "footprint.json")[0]["groups"]["8"]
    aux = source_file("valencia_rd_footprint", "ancillary.json")[0]
    grd = source_file("valencia_port_ground_readout", "grd_annotation.json")[0]
    raw_reader = a.Reader()
    cog = BoundedCog(grd["same_take_vh_cog_url"])
    with ThreadPoolExecutor(5) as pool:
        orbit_job = pool.submit(a.orbit_with_body_retry)
        chart_job = pool.submit(a.fixed_buildings)
        pulse_job = pool.submit(target.get_pulses, raw_reader, cfg)
        catalog_job = pool.submit(a.geo.load_polygons)
        cog.header()
        orbit, orbit_metadata = orbit_job.result()
        shapes, n_chart, bytes_chart, chart_digest = chart_job.result()
        catalog, catalog_bytes = catalog_job.result()
        ref, packets, time, poly = support(orbit, cfg, aux, pulse_job.result(), catalog)
    coords, counts = chart_controls(shapes, cog, orbit, time, ref, cfg, aux, poly)
    stock = stock_sizes(raw_reader)
    ref['source_object_bytes'] = stock
    lock = dict(state="predeclared_geography_and_grd_locked_before_waveform",
                predecessor_alignment_sha256=prior_digest, same_take_group=8,
                second_primary_grd_tile=TILE, predecessor_primary_grd_tile=PREVIOUS_TILE,
                secondary_raw_row=RAW_ROW, predecessor_raw_row=PREVIOUS_RAW_ROW,
                selected_range_shift_m=RANGE_SHIFT_M, selected_clock_shift_s=CLOCK_SHIFT_S,
                physical_range_nulls_m=list(RANGE_MARGINS_M), azimuth_time_nulls_s=list(TIME_MARGINS_S),
                no_refit=True, minimum_control_count=MIN_CONTROL_COUNT, raw_object_columns=list(RAW_COLUMNS),
                wavelength_carrier_hz=aux["radar_frequency_hz"], selected_utc=[utc(packets[0]), utc(packets[-1])],
                fixed_chart_query_records=n_chart, fixed_chart_query_bytes=bytes_chart,
                fixed_chart_sha256=chart_digest, fixed_chart_historical_snapshot_verified=False,
                grd_prefix_sha256=cog.prefix_sha256, grd_read_bytes_current_program=cog.used,
                total_grd_read_bytes_with_two_header_preflights=cog.used+PROBE_PREFIX_ALREADY_READ,
                grd_cap_bytes=GRD_CAP, grd_decoded_primary_tiles=sorted(cog.by_tile),
                ancillary_pulse_catalog_orbit_bytes=raw_reader.used+catalog_bytes+orbit_metadata["bytes"],
                catalog_asf_burst=cfg["previous_asf_id"], waveform_cap_bytes=target.CAP,
                ais_read=False, actual_calibrated_search_area_km2=None, actual_scored_area_km2=None,
                actual_raw_waveform_bytes=0, **counts, **ref)
    print(lock, flush=True)
    lock_path = HERE / "geometry_lock.json"
    with lock_path.open("x", encoding="utf-8") as output:
        json.dump(lock, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
    receipt = dict(geometry_lock_sha256=sha256(lock_path.read_bytes()).hexdigest())
    if len(coords) < MIN_CONTROL_COUNT:
        lock["state"] = "insufficient_locked_public_fixed_controls"
    else:
        rd, waveform = a.iq_replay(ref, cfg, packets)
        result = fixed_evaluation(orbit, time, coords, rd, cfg, aux, ref)
        lock.update(result, state="actual_disjoint_same_take_fixed_hypothesis_test_complete",
                    actual_raw_waveform_bytes=waveform)
    receipt.update(lock)
    out_receipt = HERE / "validation.json"
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    print(receipt, flush=True)


if __name__ == "__main__":
    run()
