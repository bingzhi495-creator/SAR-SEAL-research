"""Candidate-aligned metadata-only offsets for the first azimuth ambiguity."""

from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_native_window_transfer"))
from extract import ordinary, WIDTHS


def offset_vector(project, params, coord):
    _, row, col = coord.T
    geo, prf, _, _, rates, _ = params
    ka = np.interp(col, np.arange(len(rates)), rates)
    if not np.all(np.isfinite(ka) & (np.abs(ka) > 0.)):
        raise ValueError("A local azimuth FM rate must be finite and nonzero")
    # Differentiate the projected same-column bilinear chip map at the candidate.
    # The short chord stays inside the source crop even at row 0 or 511.
    lo, hi = np.maximum(0., row - .5), np.minimum(511., row + .5)
    at_low = np.column_stack(project(*geo.geo(lo, col)[::-1]))
    at_high = np.column_stack(project(*geo.geo(hi, col)[::-1]))
    dt = (hi - lo) * geo.line_interval
    return (at_high - at_low) / dt[:, None] * (prf / np.abs(ka))[:, None]


def outranks(width, margin, owner, other_width, other_margin, other_owner):
    better_margin = (margin > other_margin) | ((margin == other_margin) & (owner < other_owner))
    return (width > other_width) | ((width == other_width) & better_margin)


def july19_calibration(data, project, scope_indexes):
    import july19

    api, _, _, _, view = july19.bind(data, project)
    charts, _ = july19.eligible_charts(project, view, api)
    assignment = Assignment(len(view.xy))
    for chart, (_, _, params, indexes, coordinate, margin, measured, _, _) in charts.items():
        assignment.retain(view, chart, params, indexes, coordinate, margin, measured, measured)
    if not (assignment.width[0] >= 2).all():
        raise ValueError("July 19 disagrees with the previously verified full 64/128-pulse support")
    assignment.save(data, july19.DAY, view, scope_indexes)


class Assignment:
    def __init__(self, size):
        self.owner = np.full((2, size), -1, int)
        self.width = np.zeros((2, size), int)
        self.margin = np.full((2, size), -np.inf)
        self.runner_owner = np.full(size, -1, int)
        self.runner_width = np.zeros(size, int)
        self.runner_margin = np.full(size, -np.inf)
        self.offset = np.zeros((size, 2))

    def retain(self, view, chart, params, indexes, coordinate, margins, lower, upper):
        for k, mask in enumerate((lower, upper)):
            width = mask.sum(axis=1)
            previous = self.width[k, indexes]
            take = (width > 0) & outranks(width, margins, chart, previous,
                                         self.margin[k, indexes], self.owner[k, indexes])
            selected = indexes[take]
            if k == 1:
                runner = (width > 0) & ~take & outranks(width, margins, chart, self.runner_width[indexes],
                                                        self.runner_margin[indexes], self.runner_owner[indexes])
                secondary = indexes[runner]
                self.runner_width[secondary] = width[runner]
                self.runner_margin[secondary] = margins[runner]
                self.runner_owner[secondary] = chart
                self.runner_width[selected] = self.width[k, selected]
                self.runner_margin[selected] = self.margin[k, selected]
                self.runner_owner[selected] = self.owner[k, selected]
            self.width[k, selected] = width[take]
            self.margin[k, selected] = margins[take]
            self.owner[k, selected] = chart
            if k == 0 and len(selected):
                vv = offset_vector(view.forward, params[0], coordinate[take])
                vh = offset_vector(view.forward, params[1], coordinate[take])
                np.testing.assert_allclose(vv, vh, rtol=1.e-9, atol=1.e-5)
                self.offset[selected] = vh

    def save(self, data, day, view, scope_indexes):
        output = ordinary(data) / HERE.name
        output.mkdir(exist_ok=True)
        ordinary(output)
        destination = output / f"{day}_geometry.npz"
        pending = destination.with_suffix(".part")
        arrays = {}
        nominal_width = np.array([0, *WIDTHS])
        for scope, calls, rows in scope_indexes(view):
            geom = self.width[0, rows] > 0
            same_owner = geom & (self.owner[0, rows] == self.owner[1, rows])
            strongest_competitor = np.where(same_owner, self.runner_width[rows], self.width[1, rows])
            competitor_margin = np.where(same_owner, self.runner_margin[rows], self.margin[1, rows])
            competitor_owner = np.where(same_owner, self.runner_owner[rows], self.owner[1, rows])
            guaranteed_owner = geom & outranks(self.width[0, rows], self.margin[0, rows], self.owner[0, rows],
                                                strongest_competitor, competitor_margin, competitor_owner)
            arrays[f"{scope}_calls"] = calls
            arrays[f"{scope}_offset_en"] = self.offset[rows].astype(np.float32)
            arrays[f"{scope}_geom"] = geom
            arrays[f"{scope}_same_owner_minmax"] = same_owner
            arrays[f"{scope}_owner_guaranteed"] = guaranteed_owner
            arrays[f"{scope}_min_width"] = nominal_width[self.width[0, rows]]
            arrays[f"{scope}_max_width"] = nominal_width[self.width[1, rows]]
            print(day, scope, "geometry", int(geom.sum()), "/", len(rows),
                  "same owner at both bounds", int(same_owner.sum()),
                  "strictly guaranteed owner", int(guaranteed_owner.sum()), flush=True)
        with pending.open("wb") as f:
            np.savez_compressed(f, **arrays)
        pending.replace(destination)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "west_burst_dual_look"))
    from burst_coverage import main, scope_indexes

    if "--july19-calibration" in sys.argv:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--july19-calibration", action="store_true")
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--project", type=Path, required=True)
        args = parser.parse_args()
        july19_calibration(args.data, args.project, scope_indexes)
    else:
        sys.argv.append("--ambiguity")
        main()
