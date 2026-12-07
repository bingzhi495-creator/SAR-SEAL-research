"""Check the ordinary G10 alarm input and dual-polarized local sampling support."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "denmark_october_wake_probe"))
from probe import focus, geometry as legacy_geometry, target_tiles


POINT_STEP = 32
RADII = np.concatenate([np.arange(start, end + 1, POINT_STEP) for start, end in (
    (192, 384), (512, 704), (832, 1024))])
ANGLES = 32
PARALLEL_OFFSETS = np.arange(-320, 321, 160)
FLANK = np.array([-96., 0., 96.])
CAP_PER_POL = 16 << 20
WINDOWS = (40, 44)
NATIVE_NEIGHBOURS = np.arange(-2, 3)


def read(path):
    return json.loads(path.read_bytes())


def candidate_pool(data):
    source = focus.archive(data)
    alarms = np.unique(np.vstack([source[k] for k in focus.FIELDS[1:]]), axis=0)
    previous = read(PUBLIC / "denmark_october_focus_control" / "comparison.json")
    assert len(alarms) == previous["sampled_alarms"]["unique_union"]["alarm_count"] == 14
    assert len(source["core"]) == 80459
    assert np.all(cKDTree(source["core"]).query(alarms)[0] == 0)
    return source, alarms


def parallel_sample_points(alarms):
    radians = np.arange(ANGLES) * 2 * np.pi / ANGLES
    tail = np.column_stack((np.cos(radians), np.sin(radians)))
    cross = np.column_stack((-tail[:, 1], tail[:, 0]))
    lengthwise = RADII[None, None, :, None, None] * tail[:, None, None, None, :]
    lateral = (PARALLEL_OFFSETS[:, None] + FLANK)[None, :, None, :, None] * cross[:, None, None, None, :]
    return alarms[:, None, None, None, None, :] + lengthwise + lateral


def quantiles(numbers):
    values = np.asarray(numbers, dtype=float)
    return None if values.size == 0 else np.quantile(values, (0, .5, 1)).tolist()


def native_report(project, data, alarms, selection=None):
    sys.path[:0] = [str(project / "october_independent_pass"),
                    str(PUBLIC / "norway_aperture_compare"), str(PUBLIC / "october_tops_window_transfer")]
    from map_pass import GPS_AT_REF, centres, geo, read_orbit, roster
    from projector import C, geometry
    from transfer_windows import sample_power

    cache = data / "october_independent_pass" / "private"
    ordinary = data / "october_echo_intake" / "private" / "groups" / "10"
    fixed = ordinary / "power_clock_10.json"
    clock = read(fixed)
    packets = read(ordinary / "timing.json")
    epoch = clock["epoch_utc"]
    times = np.array(clock["centres_s"])
    ticks = np.array([row["coarse_time"] + row["fine_time"] - GPS_AT_REF for row in packets])
    start = np.arange(0, len(ticks) - 63, 16)
    assert len(ticks) == 1410 and np.all(np.diff(ticks) > 0)
    np.testing.assert_array_equal(times, (ticks[start] + ticks[start + 63]) / 2)
    assert start[WINDOWS[1]] - start[WINDOWS[0]] == 64
    orbit_name = read(project / "october_independent_pass" / "geocheck.json")["orbit_product"]
    orbit = read_orbit(cache / orbit_name)
    anno = cache / "official_xml" / focus.GRD / "annotation_vv.xml"
    calibration = geo(packets, anno, anno.parent / "manifest.safe")
    origin = calibration["physical_range_origin_s"]
    fs, fc, pri = calibration["fs"], calibration["carrier_hz"], clock["pri_s"]
    native_power = np.load(ordinary / "power_10.npy", mmap_mode="r", allow_pickle=False)
    assert native_power.shape == (85, 64, 17218)
    with np.load(cache / "10" / "sea_103D.npz", allow_pickle=False) as original:
        mask, power, xy = [original[key] for key in ("mask", "power", "xy")]
    error, indices = cKDTree(xy).query(alarms)
    assert np.all(error == 0)
    mapping, coast = roster()
    burst = shape(mapping[10]["geometry"])
    allowed, xyz, _, _ = centres(anno, burst, burst.intersection(coast), 12,
                                  intensity_reader=lambda _, rows, cols: np.ones((len(rows), len(cols))))
    assert np.all(allowed[mask]) and allowed.shape == mask.shape
    points = xyz[:, mask[allowed], :][:, indices, :]
    position = np.stack(Transformer.from_crs(4978, 3035, always_xy=True).transform(*points.mean(axis=0).T)[:2], axis=1)
    np.testing.assert_allclose(position, alarms, atol=1.e-7, rtol=0)
    delay, frequency = geometry(points.reshape(-1, 3), times, clock["rank_swst_s"], orbit, fc)
    col = (delay - origin) * fs
    values, valid = sample_power(native_power, frequency, col, pri)
    recovered = ((values * valid).sum(axis=1) / valid.sum(axis=1)).reshape(4, -1).mean(axis=0)
    relative = np.max(np.abs(recovered / power[mask][indices] - 1))
    assert relative < 2.e-12

    # Optional diagnostic. Each 5×5 patch is physically measured around a predicted
    # point; its brightest cell can still be clutter or an unrelated scatterer.
    delay, rate = geometry(points.mean(axis=0), times[list(WINDOWS)], clock["rank_swst_s"], orbit, fc)
    center_r = (delay - origin) * fs
    center_f = rate * pri * 64 + 32
    r = np.rint(center_r).astype(int)[:, :, None] + NATIVE_NEIGHBOURS
    f = (np.rint(center_f).astype(int)[:, :, None] + NATIVE_NEIGHBOURS) % 64
    supported = (r.min(axis=-1) >= 0) & (r.max(axis=-1) < native_power.shape[-1])
    values = native_power[np.array(WINDOWS)[None, :, None, None], f[:, :, :, None],
                          np.clip(r, 0, native_power.shape[-1] - 1)[:, :, None, :]]
    intact = supported & np.isfinite(values).all(axis=(2, 3)) & (values > 0).all(axis=(2, 3))
    max_position = np.argmax(values.reshape(len(alarms), len(WINDOWS), -1), axis=-1)
    possible_peak = intact & (max_position // 5 > 0) & (max_position // 5 < 4)
    possible_peak &= (max_position % 5 > 0) & (max_position % 5 < 4)
    read_peak = r[np.arange(len(alarms))[:, None], np.arange(len(WINDOWS)), max_position % 5] - center_r
    both_peaks = possible_peak.all(axis=1)
    single_range = both_peaks & (np.abs(read_peak[:, 1] - read_peak[:, 0]) <= 1)
    if selection is not None:
        selection["one_sample_residual_agreement"] = single_range
    resolution = C / (2 * fs)
    return dict(verified_centres=len(indices), verified_measured_power_max_relative_difference=float(relative),
                measured_support_per_subpoint=quantiles(valid.sum(axis=1)),
                historical_alarm_native_peak_assigned=False, epoch_utc=epoch, pulse_interval_s=pri,
                packet_delay_s=clock["rank_swst_s"], calibrated_range_origin_s=origin,
                calibrated_minus_packet_delay_slant_m=(origin-clock["rank_swst_s"])*C/2,
                sampled_slant_range_spacing_m=resolution, group_power_shape=list(native_power.shape),
                radar_first_last_window_times_s=times[[0, -1]].tolist(),
                fixed_neighborhood=dict(indices=list(WINDOWS), first_pulse_indices=start[list(WINDOWS)].tolist(),
                    centers_s=times[list(WINDOWS)].tolist(), measured_both=int(intact.all(axis=1).sum()),
                    patch_inside_local_peak_per_window=possible_peak.sum(axis=0).tolist(),
                    patch_inside_local_peak_in_both=int(both_peaks.sum()),
                    both_inside_and_range_residual_agrees_within_one_sample=int(single_range.sum()),
                    paired_abs_range_residual_difference_m=quantiles(
                        np.abs(read_peak[both_peaks, 1] - read_peak[both_peaks, 0])*resolution),
                    local_peak_is_candidate_diagnostic_not_identified_target=True))


def focus_samples(source, alarms, native):
    legacy = legacy_geometry(alarms)
    extension = parallel_sample_points(alarms)
    combined = np.concatenate((legacy.reshape(-1, 2), extension.reshape(-1, 2)))
    unique, inverse = np.unique(combined, return_inverse=True, axis=0)
    projected = focus.transform_xy(Transformer.from_crs(focus.BANK_EPSG, focus.GRD_SAMPLER_EPSG,
                                                       always_xy=True), unique)
    nearest = cKDTree(source["core"]).query(unique)[0] <= focus.CORE_NEAR
    cache = HERE / "no_local_focused_cache"
    if cache.exists():
        raise ValueError("Expected explicit network-only focused image sampling")
    readers = {}
    plans = {}
    for pol in ("VV", "VH"):
        lowered = pol.lower()
        reader = focus.PolarGRD(focus.GRD, f"{focus.GRD_BASE}/measurement/iw-{lowered}.tiff",
                                f"{focus.GRD_BASE}/annotation/iw-{lowered}.xml", focus.ZONE, cache,
                                polarization=pol, fetch=True, max_network_bytes=CAP_PER_POL)
        count, compressed = target_tiles(reader, projected)
        plans[pol] = dict(tiles=count, wave_bytes=int(compressed), metadata_bytes=reader.network_bytes,
                          full_plan_bytes=reader.network_bytes + int(compressed))
        readers[pol] = reader
    print("Locked actual compressed tile and metadata budget:", plans, flush=True)
    if any(item["full_plan_bytes"] > CAP_PER_POL for item in plans.values()):
        return dict(status="METADATA_BUDGET_ONLY", limit_per_pol=CAP_PER_POL, plans=plans)
    support, receipt = {}, {}
    for pol, radar in readers.items():
        _, _, db = radar.sample(projected)
        support[pol] = np.isfinite(db)[inverse]
        receipt[pol] = radar.receipt
        assert receipt[pol]["network_bytes"] <= plans[pol]["full_plan_bytes"]
    peer = support["VV"] & support["VH"]
    measured_common = peer & nearest[inverse]
    registered_count = legacy.size//2
    local = measured_common[registered_count:].reshape(extension.shape[:-1])
    line = local.all(axis=(-1, -2))
    controls = (line & np.roll(line, ANGLES//4, axis=1) & np.roll(line, -ANGLES//4, axis=1))
    controls_with_shift = controls[:, :, 1:-1] & line[:, :, :-2] & line[:, :, 2:]
    split = lambda s, before: int(s[:registered_count].sum() if before else s[registered_count:].sum())
    return dict(status="MEASURED", plans=plans, receipt=receipt, unique_requested_points=len(unique),
                limit_per_pol=CAP_PER_POL, sampled_native_power_polarization="VV", physical_support_from_native=native,
                legacy=dict(points=registered_count, finite_vv=split(support["VV"], True),
                    finite_vh=split(support["VH"], True), dual_finite=split(peer, True),
                    dual_finite_and_near_rd_core=split(measured_common, True)),
                offset_lines=dict(points=extension.size//2, directions=ANGLES,
                    parallel_offsets_m=PARALLEL_OFFSETS.tolist(), offsets_from_axis_m=FLANK.tolist(),
                    radial_distances_m=RADII.tolist(), finite_vv=split(support["VV"], False),
                    finite_vh=split(support["VH"], False), dual_finite=split(peer, False),
                    dual_finite_and_near_rd_core=int(local.sum()), lines=int(line.size),
                    complete_dual_lines=int(line.sum()), complete_with_90deg_controls=int(controls.sum()),
                    complete_with_90deg_and_parallel_controls=int(controls_with_shift.sum()),
                    alarms_with_a_complete_controlled_line=int(controls_with_shift.any(axis=(1, 2)).sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    source, alarms = candidate_pool(args.data)
    native = native_report(args.project, args.data, alarms)
    result = dict(group=10, date="2024-10-26", alarms=len(alarms),
                  source_arm_counts={key: len(source[key]) for key in focus.FIELDS[1:]},
                  ordered_position_sha256=sha256(alarms.astype("<f8").tobytes()).hexdigest(),
                  candidate_scope="Exact union of three previously declared low-budget G10 subsets.",
                  fixed_native_geometry_and_power=native, raw_network_bytes_new=0,
                  ais_input=False, admitted_formal_area_km2=0., fitted_wake_or_position=False,
                  optical_or_independent_ground_positions=False, grd=focus.GRD)
    result.update(focused_support=focus_samples(source, alarms, native))
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    out = HERE / "results.json"
    if args.verify:
        assert out.read_text(encoding="utf-8") == text
        print("Independent bounded GRD and native receipt reproduced.")
    else:
        with out.open("x", encoding="utf-8") as file:
            file.write(text)
        print(out)


if __name__ == "__main__":
    main()
