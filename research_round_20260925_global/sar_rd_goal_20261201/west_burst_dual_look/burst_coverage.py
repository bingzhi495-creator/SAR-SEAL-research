"""Audit distinct Sentinel-1 burst observations on fixed West Africa candidates."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_native_window_transfer"))
import extract as native

HISTORICAL = {"20200724": 379, "20200824": 187, "20200910": 301}
HALF_SPAN = (np.array(native.WIDTHS) - 1) / 2


@dataclass(frozen=True, order=True)
class Burst:
    swath: int
    index: int
    utc: datetime


def time_utc(node, name):
    return datetime.fromisoformat(node.findtext(name).rstrip("Z")).replace(tzinfo=timezone.utc)


def burst_time(annotation, params, header, swath):
    first = int(header.findtext("ProcessingData/Corner_Coord/SARData_Line").split()[0])
    clocks = []
    for geo, *_ in params:
        doc = annotation(geo.safe_path)
        index = first // len(geo.first_valid)
        burst = doc.findall(".//burstList/burst")[index]
        clocks.append((index, time_utc(burst, "sensingTime"), time_utc(burst, "azimuthTime")))
    if clocks[0] != clocks[1] or params[0][1] != params[1][1] or params[0][0].cropped_start != params[1][0].cropped_start:
        raise ValueError("VV and VH acquisition clocks diverge")
    index, sensing, _ = clocks[0]
    return Burst(swath, index, sensing)


class Support:
    def __init__(self, size):
        self.bursts = {}
        self.size = size

    def add(self, burst, indexes, mask, center, prf):
        if burst not in self.bursts:
            shape = (self.size, len(native.WIDTHS))
            self.bursts[burst] = np.zeros(shape, np.int16), np.full(shape, np.inf), np.full(shape, -np.inf)
        counts, start, stop = self.bursts[burst]
        counts[indexes] += mask
        start[indexes] = np.minimum(start[indexes], np.where(mask, center[:, None] - HALF_SPAN / prf, np.inf))
        stop[indexes] = np.maximum(stop[indexes], np.where(mask, center[:, None] + HALF_SPAN / prf, -np.inf))

    def metrics(self, indexes):
        shape = len(indexes), len(native.WIDTHS)
        active = {key: (n[indexes] > 0, lo[indexes], hi[indexes]) for key, (n, lo, hi) in self.bursts.items()}
        occupied = sum((v[0] for v in active.values()), np.zeros(shape, np.int16))
        duplicate = np.logical_or.reduce([v[0][indexes] > 1 for v in self.bursts.values()], axis=0)
        multi_times = np.zeros(shape, bool)
        adjacent = np.zeros(shape, bool)
        cross_swath = np.zeros(shape, bool)
        disjoint = np.zeros(shape, bool)
        for a, b in combinations(sorted(active), 2):
            a_present, a_start, a_stop = active[a]
            b_present, b_start, b_stop = active[b]
            shared = a_present & b_present
            if a.swath != b.swath:
                cross_swath |= shared
            if a.utc != b.utc:
                multi_times |= shared
                if a.swath == b.swath and abs(a.index - b.index) == 1:
                    adjacent |= shared
                disjoint |= shared & ((a_stop < b_start) | (b_stop < a_start))
        counts = dict(any_burst=occupied > 0, multiple_bursts=occupied > 1,
                      same_burst_multiple_chips=duplicate, distinct_sensing_times=multi_times,
                      adjacent_same_swath_distinct_times=adjacent, cross_swath=cross_swath,
                      disjoint_pulse_windows=disjoint)
        return [{**{k: int(v[:, j].sum()) for k, v in counts.items()},
                 "max_bursts": int(occupied[:, j].max())}
                for j in range(len(native.WIDTHS))]


def inputs(data, day):
    with native.load(data / "native_rd_chart_rerank/derived" / f"{day}_chart.npz") as roster:
        chips = sorted(zip(roster["ids"].astype(int), roster["swath"].astype(int)))
    path = native.ordinary(PUBLIC / "west_complete_rd_fallback" / f"native_support_{day}.json")
    source = json.loads(path.read_text(encoding="utf-8"))["source"]
    if len(chips) != HISTORICAL[day] or len(chips) != source["chips"]:
        raise ValueError("Chart set and public receipt differ")
    return chips, source["paired_complex_header_rows_min"], source["paired_complex_header_rows_max"]


def bounds(params, coordinate, upper, short_height):
    center, row, _ = coordinate.T
    last = center[:, None] + np.array(native.WIDTHS) // 2 - 1
    central = np.logical_and.reduce([p[0].pulse(row) < short_height for p in params])
    return upper & (last < short_height) & central[:, None]


def iterate(data, project, day, api):
    from rc_geolocation import _annotation

    chips, short_height, long_height = inputs(data, day)
    view, tree = native.prepare(data, project, day, api)

    def stream():
        epoch = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
        for chart, swath in chips:
            chart, swath = int(chart), int(swath)
            geom = native.crop_geometry(project, view, tree, chart, str(swath), long_height, api)
            _, _, params, indexes, coord, margin, upper, _, _ = geom
            if not len(indexes):
                continue
            header = native.source_header(project, chart, view.product, str(swath))
            burst = burst_time(_annotation, params, header, swath)
            geo, prf, *_ = params[1]
            center = (burst.utc - epoch).total_seconds() + (geo.cropped_start - 1 + coord[:, 0] - .5) / prf
            lower = bounds(params, coord, upper, short_height)
            yield chart, burst, params, indexes, coord, margin, lower, upper, center, prf

    return view, (short_height, long_height), stream()


def scope_indexes(view):
    start = 0
    for scope, calls in view.calls.items():
        yield scope, calls, view.inverse[start:start + len(calls)]
        start += len(calls)


def day_report(data, project, day, api, ambiguity=None):
    view, height, stream = iterate(data, project, day, api)
    lo, hi = Support(len(view.xy)), Support(len(view.xy))
    assignments = None if ambiguity is None else ambiguity.Assignment(len(view.xy))
    for chart, burst, params, indexes, coord, margin, lower, upper, center, prf in stream:
        lo.add(burst, indexes, lower, center, prf)
        hi.add(burst, indexes, upper, center, prf)
        if assignments is not None:
            assignments.retain(view, chart, params, indexes, coord, margin, lower, upper)
    lock = native.ordinary(PUBLIC / "dense_polar_channels/thresholds.json")
    floor = json.loads(lock.read_text(encoding="utf-8"))["locks"]["aligned"]["cal_recall80"]
    forms = {}
    for scope, calls, indexes in scope_indexes(view):
        old = view.old_measured[scope]
        guaranteed = np.any([record[0][indexes, 2] > 0 for record in lo.bursts.values()], axis=0)
        possible = np.any([record[0][indexes, 2] > 0 for record in hi.bursts.values()], axis=0)
        if not np.all((~guaranteed | old) & (~old | possible)):
            raise ValueError("Historical 256-pulse support falls outside the metadata bounds")
        forms[scope] = indexes
        if scope == "full" and day != native.DAYS[0]:
            with native.load(data / "paired_dense_teacher" / f"{day}_calls.npz") as saved:
                np.testing.assert_array_equal(calls, saved["ordinary"])
            forms["original_workpoint"] = indexes[calls[:, 0] >= floor]
    if assignments is not None:
        assignments.save(data, day, view, scope_indexes)
    return dict(paired_header_height_bounds=list(height), roster_rows=HISTORICAL[day],
                supported_burst_groups=len(hi.bursts),
                groups_by_swath=dict(Counter(b.swath for b in hi.bursts)),
                scopes={name: dict(rows=len(indexes), guaranteed=lo.metrics(indexes),
                                   possible=hi.metrics(indexes)) for name, indexes in forms.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--days", choices=native.DAYS, nargs="+", default=native.DAYS)
    parser.add_argument("--ambiguity", action="store_true")
    args = parser.parse_args()
    ambiguity = None
    if args.ambiguity:
        sys.path.insert(0, str(PUBLIC / "west_azimuth_ambiguity"))
        import geometry as ambiguity
    api = native.bind(args.project)
    result = dict(widths=list(native.WIDTHS), reference_labels_used=False, raw_samples_read=False,
                  distinct_burst_definition="SAFE swath, burst index and exact UTC sensing time, common VV/VH clocks",
                  days={})
    for day in args.days:
        result["days"][day] = day_report(args.data, args.project, day, api, ambiguity)
        print(day, result["days"][day], flush=True)
    path = native.ordinary(HERE) / "coverage.json"
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


if __name__ == "__main__":
    main()
