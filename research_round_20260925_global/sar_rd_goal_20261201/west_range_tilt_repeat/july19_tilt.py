"""Measure the calibrated July 19 range–Doppler tilt from ordinary complex data."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_native_window_transfer"))
import july19 as native


def tilt_helper():
    path = native.ordinary(HERE / "extract.py")
    key = "ordinary_range_tilt_repeat_extract"
    specification = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[key] = module
    specification.loader.exec_module(module)
    return module


def choose(data, project, helper):
    api, chunk, snapshot, grid, view = native.bind(data, project)
    geometry, registered = native.eligible_charts(project, view, api)
    count = len(view.calls["full"])
    chart_id = np.full(count, -1, int)
    widths = np.zeros(count, int)
    margins = np.full(count, -np.inf)
    only_center_support = np.zeros(count, bool)
    for chart, layout in geometry.items():
        n, _, params, sites, coords, margin, measured, _, width = layout
        only_center_support[sites] |= measured[:, 1]
        window = np.flatnonzero(measured[:, 1])
        allowed = np.zeros(len(sites), bool)
        allowed[window] = helper.support(params, coords[window], n, api[7])
        edge = (margin > margins[sites]) | ((margin == margins[sites]) & (chart < chart_id[sites]))
        better = allowed & ((width > widths[sites]) | ((width == widths[sites]) & edge))
        chart_id[sites[better]] = chart
        widths[sites[better]] = width[better]
        margins[sites[better]] = margin[better]

    cohorts = {}
    for chart, layout in geometry.items():
        n, swath, params, sites, coords, _, _, nominal, _ = layout
        keep = chart_id[sites] == chart
        if keep.any():
            cohorts[chart] = n, swath, params, sites[keep], coords[keep], nominal[keep, 1]
    if not only_center_support.all() or sum(len(x[3]) for x in cohorts.values()) != (chart_id >= 0).sum():
        raise ValueError("The new 9-tap support is inconsistent with the original native cohort")
    print("July19 exact candidates", count, "matching 9-tap charts", len(cohorts),
          "with complete 128 by 9 geometry", int((chart_id >= 0).sum()), flush=True)
    return (api, chunk, snapshot, view, cohorts, chart_id >= 0), {
        "public_complete_native_chart_count": registered,
        "charts_intersecting_the_fixed_candidate_list": len(geometry),
        "charts_measured_for_the_tilt": len(cohorts),
        "geometry_centred_128": int(only_center_support.sum()),
        "geometry_128_with_nine_range_taps": int((chart_id >= 0).sum()),
        "recovered_grid_check": grid,
    }


def run(data, project):
    helper = tilt_helper()
    (api, chunk, snapshot, view, cohorts, physical), report = choose(data, project, helper)
    calls = view.calls["full"]
    output = np.zeros((len(calls), 2, 2, 2, 4), np.float32)
    validated = np.zeros((2, len(calls)), bool)
    beam = np.zeros(len(calls), dtype=np.int8)
    nominal = np.zeros(len(calls), bool)

    def measure(_, pol, raw, chart, geometry, phase_api):
        _, swath, params, sites, coords, strict = geometry
        for start in range(0, len(sites), 80):
            ix = slice(start, start + 80)
            line, valid = helper.measure(raw, params[pol], coords[ix], phase_api[7])
            ids = sites[ix]
            if line.shape != (len(ids), 2, 2, 4) or valid.shape != (len(ids),):
                raise ValueError("July native output cannot be stacked with the later ranges")
            output[ids, :, :, pol, :] = line
            validated[pol, ids] = valid
        beam[sites] = int(swath)
        nominal[sites] = strict

    # The reused reader retains the exact ordinary path and archive checks.
    old = native.retain
    native.retain = measure
    try:
        report.update(native.read_archive(project, view, cohorts, chunk, snapshot, api))
    finally:
        native.retain = old

    measured = physical & validated.all(axis=0)
    nominal &= measured
    beam[~measured] = 0
    output[~measured] = 0
    if not measured.any() or not np.isfinite(output).all() or not np.isin(beam[measured], (1, 2, 3)).all():
        raise ValueError("Incomplete July 19 beam or feature evidence")
    assert np.all(np.abs(output[measured, ..., 0]) <= 1.)
    assert np.all(output[measured, ..., 1:] >= 0.)
    assert np.all(output[measured, ..., 3] <= 1.)
    lock_source = PUBLIC / "dense_polar_channels" / "thresholds.json"
    cutoff = json.loads(native.ordinary(lock_source).read_bytes())["locks"]["aligned"]["cal_recall80"]
    above = calls[:, 0] >= cutoff
    assert int(above.sum()) == 265

    folder = native.ordinary(data) / HERE.name
    folder.mkdir(exist_ok=True)
    native.ordinary(folder)
    target = folder / f"{native.DAY}_tilt.npz"
    pending = target.with_suffix(".part")
    if target.exists() or pending.exists():
        raise FileExistsError("Preserve the current ordinary measurement")
    arrays = {"full_calls": calls, "full_values": output, "full_measured": measured,
              "full_nominal": nominal, "full_swath": beam}
    with pending.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(native.ordinary(pending), allow_pickle=False) as readback:
        for key, value in arrays.items():
            np.testing.assert_array_equal(readback[key], value)
    pending.replace(target)

    return dict(report, candidates=len(calls), original_recall80_candidates=int(above.sum()),
                measured=int(measured.sum()), nominal=int(nominal.sum()),
                high_score_measured=int((measured & above).sum()),
                high_score_nominal=int((nominal & above).sum()),
                measured_by_swath={str(i): int(np.sum(beam == i)) for i in (1, 2, 3)},
                flags_both_polarizations_and_same_source_crop=True,
                stored_complex_members=0, reference_labels_read=False,
                pulse_windows=[[-64, -1], [0, 63]],
                dims=["candidate", "true and quarter-PRF", "first and second 64-pulse half",
                      "VV and VH", "rho, range SD, Doppler SD, center mass"],
                archive_readback_exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    receipt = run(args.data.absolute(), args.project.absolute())
    written = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    (HERE / "july19_tilt.json").write_text(written, encoding="utf-8")
    print(written, end="", flush=True)
