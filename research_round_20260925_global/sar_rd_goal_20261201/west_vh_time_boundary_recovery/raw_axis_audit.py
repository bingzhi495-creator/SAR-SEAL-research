"""Explain whether the 47 slow-time failures are raw-file or annotation boundaries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

from recovery import HERE, PUBLIC, neighbors, window_valid


def stages(r, project, data, day, calls, guard):
    xy, lon, lat, zone = guard["ground_positions"](r, project, data, day, calls[:, 1:].astype(int))
    names = ("raw_64_rows", "raw_fixed_64x17", "finite_fixed_64x17",
             "center_column_inside_focused_rows", "center_column_inside_focused_columns",
             "center_column_passes_full_burst_line_annotation",
             "center_column_usable_without_focused_chip_bounds")
    flags = {name: np.zeros(len(calls), bool) for name in names}
    for raw, geo, index, _, center, column in guard["chip_centers"](
            r, guard["BASE"].source_dir(project, day), day, xy, lon, lat, zone):
        keep = (geo.valid(center, column)
                & (center - 32 >= 0) & (center + 32 <= len(raw)))
        ids, middle, col = index[keep], center[keep], column[keep]
        flags["raw_64_rows"][ids] = True
        if not len(ids):
            continue
        time = middle[:, None] + np.arange(-32, 32)
        row, focused_col = geo.focused(time, col[:, None])
        within_rows = (row >= 0) & (row <= 511)
        within_columns = (focused_col >= 0) & (focused_col <= 511)
        rr = np.rint(row).astype(int) + geo.burst_row - 1
        cc = np.rint(focused_col).astype(int) + geo.first_sample - 1
        mapped = np.clip(rr, 0, len(geo.first_valid) - 1)
        safe = ((rr >= 0) & (rr < len(geo.first_valid)) & (geo.first_valid[mapped] >= 0)
                & (cc >= geo.first_valid[mapped]) & (cc <= geo.last_valid[mapped]))
        for name, condition in (
                ("center_column_inside_focused_rows", within_rows),
                ("center_column_inside_focused_columns", within_columns),
                ("center_column_passes_full_burst_line_annotation", safe)):
            flags[name][ids[condition.all(axis=1)]] = True

        wide = (col - 8 >= 0) & (col + 8 < raw.shape[1])
        found = ids[wide]
        flags["raw_fixed_64x17"][found] = True
        bins = col[wide, None] + np.arange(-8, 9)
        values = raw[time[wide, :, None], bins[:, None, :]]
        if len(values):
            finite = window_valid(values)
            flags["finite_fixed_64x17"][found[finite]] = True
            eligible = finite & safe[wide].all(axis=1)
            flags["center_column_usable_without_focused_chip_bounds"][found[eligible]] = True

    reasons = Counter()
    for empty, rectangle, finite, safe, boundary in zip(
            ~flags["raw_64_rows"], flags["raw_fixed_64x17"], flags["finite_fixed_64x17"],
            flags["center_column_passes_full_burst_line_annotation"],
            flags["center_column_usable_without_focused_chip_bounds"], strict=True):
        if empty:
            reasons["original_center_out_of_recorded_pulse_extent"] += 1
        elif not rectangle:
            reasons["raw_range_rectangle_unavailable"] += 1
        elif not finite:
            reasons["rectangle_has_no_complete_finite_nonzero_read"] += 1
        elif boundary:
            reasons["interval_lost_to_focused_chip_domain"] += 1
        elif not safe:
            reasons["recorded_interval_intersects_invalid_safe_samples"] += 1
        else:
            reasons["finite_rectangle_and_valid_safe_center_not_in_same_chip"] += 1
    return dict(raw_and_mapping_stages={name: int(m.sum()) for name, m in flags.items()},
                terminal_diagnostic_counts=dict(sorted(reasons.items())))


def run(project, data, destination):
    def compare(r, cfar, early, late, cut, _support, _fit, work):
        guard = runpy.run_path(str(PUBLIC / "west_short_vh_guard_iq_prediction/guard_iq.py"))
        out = {}
        for day, (graph, source, _arm) in late().items():
            base = source["stacked"]
            native = r.engine.original(data, day, "full")
            np.testing.assert_array_equal(base[:, 1:], native[:, 1:])
            associations = [graph.neighbors[graph.order[tuple(coord)]] for coord in base[:, 1:]]
            certain = np.array([not refs and role == "explicit_nonship" for refs, role in associations])
            calls = native[(base[:, 0] >= cut) & certain]
            readout = guard["measure"](r, project, data, day, calls)
            reject = ~np.isfinite(readout).all(axis=1)
            assert (calls[:, 0] >= r.CUT).all()
            out[day] = dict(explicit_nonship_without_current_read=int(reject.sum()),
                            **stages(r, project, data, day, calls[reject], guard))
        assert sum(v["explicit_nonship_without_current_read"] for v in out.values()) == 47
        all_reasons = Counter()
        for v in out.values():
            all_reasons.update(v["terminal_diagnostic_counts"])
        r.engine.save(work / "raw_axis_audit.json",
                      dict(day=out, total=dict(sorted(all_reasons.items())), supplementary_post_hoc_diagnostic=True,
                           treated_as_valid_detector_support=False, formal_confirmation_scored=False))
    neighbors.run(project, data, destination, calibrate_followup=compare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = HERE / "raw_axis_audit.json"
    if output.exists() and not args.verify:
        raise FileExistsError("Existing raw-axis audit")
    with TemporaryDirectory(prefix="west_vh_raw_axis_", dir=args.data) as folder:
        run(args.project, args.data, Path(folder))
        generated = Path(folder) / output.name
        if args.verify:
            if generated.read_bytes() != output.read_bytes():
                raise ValueError("Independent raw-axis diagnostic differs")
        else:
            generated.replace(output)
