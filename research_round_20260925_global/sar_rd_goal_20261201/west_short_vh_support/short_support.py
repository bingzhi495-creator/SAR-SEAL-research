"""Capacity of genuinely recorded shorter VH windows at the same ordinary proposals."""

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_vh_guard_coverage/coverage.py")))
DATES = BASE.DATES


WINDOWS = ((128, 33), (96, 25), (64, 17), (48, 17))
WINDOW_STAGES = ("time_only", "range_only", "both_axes_same_chip", "complete_rectangle", "finite_nonzero")


def window_parts(geo, rows, cols, pulses, bins):
    """Retain the source CPI indexing and never pad beyond recorded samples."""
    if pulses < 4 or pulses % 2 or bins < 1 or not bins % 2:
        raise ValueError("expected an even CPI and an odd number of centered range bins")
    tt = rows[:, None] + np.arange(-(pulses // 2), pulses // 2)
    xx = cols[:, None] + np.arange(-(bins // 2), bins // 2 + 1)
    time = geo.valid(tt, cols[:, None]).all(axis=1)
    slant = geo.valid(rows[:, None], xx).all(axis=1)
    geometric = time & slant
    for lo in range(0, len(rows), 48):
        group = slice(lo, lo + 48)
        selection = np.flatnonzero(geometric[group]) + lo
        if selection.size:
            geometric[selection] = geo.valid(tt[selection, :, None], xx[selection, None, :]).all(axis=(1, 2))
    return tt, xx, time, slant, geometric


def usable_windows(raw, tt, xx):
    values = raw[tt[:, :, None], xx[:, None, :]]
    # A symmetric Hann has exactly zero weights only at the two endpoints.
    return np.isfinite(values).all(axis=(1, 2)) & np.any(values[:, 1:-1, :] != 0, axis=(1, 2))


def measure_support(r, project, data, day, positions):
    world, lon, lat, zone, utm = BASE.geometry_on_ground(r, project, data, day, positions)
    tree = cKDTree(world)
    native = r.native.radar
    stages = {"footprint": np.zeros(len(world), bool), "center_valid": np.zeros(len(world), bool)}
    by_window = {window: {name: np.zeros(len(world), bool) for name in WINDOW_STAGES} for window in WINDOWS}
    source_chips = 0
    pattern = re.compile(native.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    for fp in sorted(BASE.source_dir(project, day).glob("*-vh-*-VD_*_rescaled.npy")):
        match = pattern.fullmatch(fp.name)
        if match is None:
            raise ValueError("unexpected ordinary VH file name")
        annotation = ElementTree.parse(fp.with_name(f"DB_OPENSAR_VD_{match[7]}.xml")).getroot()
        if annotation.findtext("SARData/SARProduct").split("_")[5][:8] != day:
            raise ValueError("acquisition outside selected ordinary day")
        raw = np.load(fp, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] != 512 or raw.dtype != np.complex64:
            raise ValueError("unexpected source dimensions or sample type")
        params = native.sensor_parameters(annotation, native.SAFE[1], len(raw))
        geo = params[0]
        corner = utm(geo.longitudes, geo.latitudes, zone)
        middle = corner.mean(axis=0)
        idx = np.asarray(tree.query_ball_point(middle, np.linalg.norm(corner - middle, axis=1).max() + 100), dtype=int)
        source_chips += 1
        if not len(idx):
            continue
        image_row, image_col = native.inverse_bilinear(geo, lat[idx], lon[idx])
        inside = (image_row >= 0) & (image_row <= 511) & (image_col >= 0) & (image_col <= 511)
        idx, image_row, image_col = idx[inside], image_row[inside], image_col[inside]
        if not len(idx):
            continue
        stages["footprint"][idx] = True
        center = np.rint(geo.pulse(image_row) + 0.5).astype(int)
        column, _, _ = native.phase_coordinates(params, center - 0.5, image_row, image_col)
        column = np.rint(column).astype(int)
        valid = geo.valid(center, column)
        idx, center, column = idx[valid], center[valid], column[valid]
        stages["center_valid"][idx] = True
        if not len(idx):
            continue
        for window, source in by_window.items():
            tt, xx, time, slant, geom = window_parts(geo, center, column, *window)
            for flag, keep in (("time_only", time), ("range_only", slant),
                               ("both_axes_same_chip", time & slant), ("complete_rectangle", geom)):
                source[flag][idx[keep]] = True
            remaining = np.flatnonzero(geom & ~source["finite_nonzero"][idx])
            for lo in range(0, len(remaining), 32):
                where = remaining[lo:lo + 32]
                valid_signal = usable_windows(raw, tt[where], xx[where])
                source["finite_nonzero"][idx[where[valid_signal]]] = True
    if not source_chips:
        raise ValueError("required ordinary scene has no retained VH chips")
    for long, short in zip(WINDOWS, WINDOWS[1:]):
        for name in WINDOW_STAGES[:-1]:
            if np.any(by_window[long][name] & ~by_window[short][name]):
                raise ValueError("nested geometric support is inconsistent")
    return stages, by_window, source_chips


def stage_capacity(graph, calls, high, mask):
    return dict(proposals=int(mask.sum()), original_high_proposals=int((mask & high).sum()),
                optimal_all=BASE.capacity(graph, calls, mask), optimal_original_high=BASE.capacity(graph, calls, mask & high))


def inspect_day(r, cfar, project, data, day, scopes):
    originals = {scope: r.engine.original(data, day, scope) for scope in scopes}
    positions, inverse = np.unique(np.vstack([rows[:, 1:] for rows in originals.values()]).astype(int),
                                   axis=0, return_inverse=True)
    stages, windows, sources = measure_support(r, project, data, day, positions)
    results = {}
    cursor = 0
    for scope, calls in originals.items():
        idx = inverse[cursor:cursor + len(calls)]
        np.testing.assert_array_equal(calls[:, 1:], positions[idx])
        cursor += len(calls)
        graph, _, _ = cfar.attach(r, data, project, day, scope, (calls, calls, None), day in DATES[:2])
        high = calls[:, 0] >= r.CUT
        total = {"original": np.ones(len(calls), bool), **{name: flag[idx] for name, flag in stages.items()}}
        result = {name: stage_capacity(graph, calls, high, flag) for name, flag in total.items()}
        result["window"] = {f"{p}x{b}": {name: stage_capacity(graph, calls, high, flag[idx])
                                       for name, flag in checks.items()}
                            for (p, b), checks in windows.items()}
        results[scope] = result
    print(day, "existing", sources, "chips, full capacities",
          {w: d["finite_nonzero"]["optimal_all"] for w, d in results["full"]["window"].items()},
          "footprint / center", results["full"]["footprint"]["optimal_all"],
          results["full"]["center_valid"]["optimal_all"], flush=True)
    return results, sources


def total_for_scope(dates, scope):
    a, b = (dates[day][scope] for day in DATES[2:])
    combine = lambda first, second: {name: value + second[name] for name, value in first.items()}
    result = {name: combine(values, b[name]) for name, values in a.items() if name != "window"}
    result["window"] = {window: {stage: combine(counts, b["window"][window][stage])
                                for stage, counts in values.items()} for window, values in a["window"].items()}
    return result


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "dense_later_replay", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    if tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) != DATES:
        raise ValueError("ordinary acquisition whitelist changed")
    days, sources = {}, {}
    for day in DATES:
        scopes = ("full",) if day in DATES[:2] else tuple(r.engine.SCOPES)
        days[day], sources[day] = inspect_day(r, cfar, project, data, day, scopes)
    sums = {scope: total_for_scope(days, scope) for scope in r.engine.SCOPES}
    long = sums["full"]["window"]["128x33"]["finite_nonzero"]
    if (long["proposals"], long["optimal_original_high"], long["optimal_all"]) != (20647, 101, 116):
        raise ValueError("long VH reference support differs from earlier verified measurement")
    return dict(by_day=days, by_late_scope=sums, ordinary_source_chips=sources,
                early_late_order=list(DATES), padding_applied=False, waveform_downloaded=False,
                spatial_or_signal_arrays_written=False, guard_scores_computed=False, formal_confirmation_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    result = run(args.project, args.data)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
