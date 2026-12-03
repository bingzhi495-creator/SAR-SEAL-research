"""Measure an independently charted position in recorded native slant-range × Doppler."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
from scipy.fft import fft, fftshift
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / directory) for directory in (
    "west_short_cnn_scene", "west_chart_grd_tiepoint", "west_nested_rd_observability")]

PRODUCTS = (
    "S1A_IW_SLC__1SDV_20200824T052155_20200824T052225_034044_03F3B6_EA99",
    "S1A_IW_SLC__1SDV_20200910T053004_20200910T053034_034292_03FC65_1F7A",
)
PULSES = 64
COLUMNS = 17
GRID_M = 20
TAPER = np.hanning(PULSES)[None, :, None]


def contrasts(crop, frequency):
    """Compare measured three-Doppler × three-range power with outer range guards."""
    power = np.abs(fftshift(fft(crop * TAPER, axis=1, norm="ortho"), axes=(1,))) ** 2
    guard = (power[:, :, :5].mean(axis=(1, 2)) + power[:, :, -5:].mean(axis=(1, 2))) * .5
    doppler = (np.rint(PULSES * frequency).astype(int) + PULSES // 2) % PULSES
    bins = (doppler[:, None] + np.arange(-1, 2)) % PULSES
    central_range = power[:, :, 7:10]
    measured = central_range[np.arange(len(power))[:, None], bins].mean(axis=(1, 2))
    used = np.isfinite(power).all(axis=(1, 2)) & (guard > 0) & (measured > 0)
    score = np.full(len(power), np.nan)
    score[used] = 10 * np.log10(measured[used] / guard[used])
    return score


def scan_product(project, radar, vh, product, xy, lat, lon):
    day = product.split("_")[5][:8]
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    tree = cKDTree(xy)
    best = np.full(len(xy), -np.inf)
    result = np.full(len(xy), np.nan)
    stages = {name: np.zeros(len(xy), bool) for name in (
        "nominal_footprint", "valid_sample_center", "complete_pulse_axis",
        "complete_range_axis", "complete_rectangle")}
    sources = vh.BASE.source_dir(project, day)
    source_count = 0
    chips_with_geometry = 0
    windows_read = 0
    for path in sorted(sources.glob("*-vh-*-VD_*_rescaled.npy")):
        match = pattern.fullmatch(path.name)
        if match is None:
            raise ValueError("Unexpected OpenSAR chip pattern")
        meta = ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{match[7]}.xml")).getroot()
        if meta.findtext("SARData/SARProduct") != product:
            raise ValueError("Unexpected acquisition in ordinary native source")
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] != 512 or raw.dtype != np.complex64:
            raise ValueError("Unexpected recorded waveform shape or dtype")
        source_count += 1
        parameters = radar.sensor_parameters(meta, radar.SAFE[1], len(raw))
        geo = parameters[0]
        corners = vh.utm(geo.longitudes, geo.latitudes, 31)
        middle = corners.mean(axis=0)
        radius = np.linalg.norm(corners - middle, axis=1).max() + 100
        ids = np.asarray(tree.query_ball_point(middle, radius), dtype=int)
        if not len(ids):
            continue
        row, col = radar.inverse_bilinear(geo, lat[ids], lon[ids])
        inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
        ids, row, col = ids[inside], row[inside], col[inside]
        if not len(ids):
            continue
        stages["nominal_footprint"][ids] = True
        chips_with_geometry += 1
        center = np.rint(geo.pulse(row) + .5).astype(int)
        ranges, frequencies, _ = radar.phase_coordinates(parameters, center - .5, row, col)
        ranges = np.rint(ranges).astype(int)
        valid = geo.valid(center, ranges)
        ids, row, center, ranges, frequencies = (v[valid] for v in
                                                 (ids, row, center, ranges, frequencies))
        stages["valid_sample_center"][ids] = True
        times, cells, time_ok, range_ok, present = vh.window_parts(geo, center, ranges, PULSES, COLUMNS)
        stages["complete_pulse_axis"][ids[time_ok]] = True
        stages["complete_range_axis"][ids[range_ok]] = True
        stages["complete_rectangle"][ids[present]] = True
        margin = np.minimum.reduce((row, 511 - row, center - PULSES // 2,
                                    len(raw) - center - PULSES // 2,
                                    ranges - COLUMNS // 2, 511 - COLUMNS // 2 - ranges))
        keep = np.flatnonzero(present & (margin > best[ids]))
        for start in range(0, len(keep), 32):
            group = keep[start:start + 32]
            crop = raw[times[group, :, None], cells[group, None, :]]
            score = contrasts(crop, frequencies[group])
            windows_read += len(group)
            used = np.isfinite(score)
            result[ids[group[used]]] = score[used]
            best[ids[group[used]]] = margin[group[used]]
    if not source_count:
        raise FileNotFoundError(f"Ordinary OpenSAR waveform source unavailable for {day}")
    stages["finite_positive_rd"] = np.isfinite(result)
    coverage = {"product": product, "source_chips": source_count,
                "chip_footprints_with_chart_control_domain": chips_with_geometry,
                "unique_domain_cells_in_chip_footprint": int(stages["nominal_footprint"].sum()),
                "unique_complete_window_centers": int(stages["complete_rectangle"].sum()),
                "native_windows_read": windows_read}
    return result, coverage, stages


def run(project, ocean, longitude, latitude):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    import measure as radar
    import measure_tiepoint as grd
    import vh_reader as vh
    from shapely import contains_xy

    origin = vh.utm(longitude, latitude, 31)
    direction = np.arange(8) * np.pi / 4
    centers = np.vstack((origin, origin + 350 * np.column_stack(
        (np.cos(direction), np.sin(direction)))))
    axis = np.arange(-220, 221, GRID_M)
    east, north = np.meshgrid(axis, axis)
    offsets = np.column_stack((east.ravel(), north.ravel()))
    distance2 = np.square(offsets).sum(axis=1)
    inner = distance2 <= 60**2
    ring = (distance2 >= 100**2) & (distance2 <= 220**2)
    offsets, inner, ring = offsets[inner | ring], inner[inner | ring], ring[inner | ring]
    points = centers[:, None] + offsets[None]
    lat, lon = vh.inverse_utm(points.reshape(-1, 2), 31).T
    waters = contains_xy(grd.local_water(ocean, longitude, latitude), lon, lat).reshape(points.shape[:2])
    with ThreadPoolExecutor(2) as executor:
        collected = list(executor.map(
            lambda product: scan_product(project, radar, vh, product,
                                         points.reshape(-1, 2), lat, lon), PRODUCTS))
    runs, passing = [], []
    for values, coverage, stages in collected:
        values = values.reshape(waters.shape)
        measurements = [grd.measure_site(v, offsets, inner, ring, w)
                        for v, w in zip(values, waters, strict=True)]
        site, peak = measurements[0]
        controls = [m["standardized_peak"] for m, _ in measurements[1:]
                    if "standardized_peak" in m]
        pass_contrast = (peak is not None and len(controls) >= 5
                         and site["standardized_peak"] >= grd.MINIMUM_SCORE
                         and site["standardized_peak"] > max(controls))
        if pass_contrast:
            passing.append(peak)
        center_score = values[0, np.flatnonzero((offsets == 0).all(axis=1))[0]]
        target_domain = {key: int(mask[:len(offsets)][inner].sum())
                         for key, mask in stages.items()}
        runs.append(dict(coverage, chart_site=site, eligible_controls=len(controls),
                         chart_search_disk_cells=int(inner.sum()), chart_stage_cells=target_domain,
                         max_eligible_control_standardized_peak=max(controls, default=None),
                         exact_chart_cell_rd_contrast_db=(float(center_score) if np.isfinite(center_score) else None),
                         peak_distance_to_chart_m=float(np.linalg.norm(peak)) if peak is not None else None,
                         passes_fixed_contrast=bool(pass_contrast)))
    separation = float(np.linalg.norm(passing[0] - passing[1])) if len(passing) == 2 else None
    return {"runs": runs, "polarization": "VH", "recorded_pulses": PULSES,
            "recorded_slant_columns": COLUMNS, "zero_padding": False, "grid_spacing_m": GRID_M,
            "search_radius_m": 60, "background_ring_m": [100, 220],
            "control_offset_m": 350, "minimum_eligible_controls": 5,
            "minimum_standardized_peak": grd.MINIMUM_SCORE,
            "minimum_finite_water_fraction": grd.MINIMUM_VALID_FRACTION,
            "minimum_water_fraction": grd.MINIMUM_WATER_FRACTION,
            "peak_separation_if_both_pass_m": separation,
            "passes_both_dates_and_peak_separation": (separation is not None
                                                      and separation <= grd.MAX_REPEAT_DRIFT_M),
            "coordinates_or_waveforms_saved": False, "candidate_associations_used": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("--chart-lon-lat", required=True, type=float, nargs=2)
    cli.add_argument("--report", required=True, type=Path)
    cli_args = cli.parse_args()
    report = run(cli_args.project, cli_args.ocean, *cli_args.chart_lon_lat)
    with cli_args.report.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
