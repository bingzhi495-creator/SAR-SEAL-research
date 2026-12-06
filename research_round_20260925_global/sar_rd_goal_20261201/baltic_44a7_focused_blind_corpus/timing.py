"""Audit GRD per-line imaging time against both original numbered burst intervals."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import adjacent
import study

HERE = Path(__file__).resolve().parent
REF = datetime(2024, 10, 26, 5, 8, tzinfo=timezone.utc)


def sec(value):
    clock = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=timezone.utc)
    return (clock - REF).total_seconds()


def annotation_times(product):
    prior = study.GRD
    study.GRD = study.BASE + product + "/"
    try:
        loc = study.Geolocation("vv")
        raw, proof = study.read("annotation/iw-vv.xml", 3_500_000)
        if proof != loc.proof:
            raise ValueError("Public timing and geolocation annotation bytes differ")
    finally:
        study.GRD = prior
    annotation = study.xml(raw)
    pairs = np.asarray(sorted((float(g.findtext("line")), float(g.findtext("pixel")),
                               sec(g.findtext("azimuthTime")))
                              for g in annotation.iter("geolocationGridPoint")))
    lines = np.unique(pairs[:, 0])
    columns = np.unique(pairs[:, 1])
    times = pairs[:, 2].reshape(len(lines), len(columns))
    if np.diff(times, axis=0).min() <= 0:
        raise ValueError("Annotation zero-Doppler time must increase across line rows")
    field = RegularGridInterpolator((lines, columns), times, bounds_error=False, fill_value=np.nan)
    return loc, field, float(np.ptp(times, axis=1).max())


def run(geometry_path, group_path):
    geometry, masks = [json.loads(path.read_bytes()) for path in (geometry_path, group_path)]
    previous = HERE.parent / "baltic_44a7_iw3_groups1_4_reference" / "geometry_lock.json"
    source = json.loads(previous.read_bytes())
    intervals = {g: list(map(sec, source["groups"][g]["first_last_UTC"])) for g in ("1", "4")}
    timing = {}
    for suffix in ("E717", "103D"):
        product, = adjacent.SLICES[suffix]
        print("Checking imaging line time for", suffix, flush=True)
        loc, timestamp_field, cross_range_time_span = annotation_times(product)
        selected = {g: [] for g in intervals}
        for tile in geometry["lattice_tiles"]:
            point, wet = study.ground_points(geometry, tile)
            just_1, just_4, both = adjacent.cohort_mask(tile, masks, geometry["cells_per_lattice_side"],
                                                     geometry["pixels_per_cell_side"])[:, wet]
            coords = loc.points(point)
            valid = np.isfinite(coords).all(axis=1) & np.all(
                (coords >= -.5) & (coords < np.asarray(loc.dimensions) - .5), axis=1)
            when = timestamp_field(coords)
            for g, footprint in zip(intervals, (just_1 | both, just_4 | both), strict=True):
                selected[g].append(when[valid & footprint])
        timing[suffix] = {"max_annotation_row_cross_range_time_span_s": cross_range_time_span}
        for g, timeseries in selected.items():
            recorded = np.concatenate(timeseries)
            low, high = intervals[g]
            escape = np.maximum(np.maximum(low - recorded, recorded - high), 0.)
            timing[suffix][g] = dict(
                finite_line_times=int(np.isfinite(recorded).sum()),
                inside_numbered_group_packet_span=int((escape == 0).sum()),
                line_time_span_relative_s=([float(recorded.min()), float(recorded.max())] if recorded.size else None),
                distance_to_group_span_quantiles_s=(np.quantile(escape, [0,.5,1]).tolist()
                                                    if recorded.size else None))
    study.save(HERE / "time_scope.json", dict(
        native_group_geometry_sha256=study.digest(previous.read_bytes()),
        annotation_scope_sha256=study.digest((HERE / "adjacent_annotation.json").read_bytes()),
        utc_reference=REF.isoformat(), group_packet_intervals_relative_s=intervals,
        interpretation="Product annotation zero-Doppler azimuth time versus entire numbered receive packet burst; illumination intervals, per-cell 64-pulse equivalence and moving-vessel truth are not established",
        line_time_by_slice=timing, formal_confirmation_scored=False))
    print(timing, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("local_geometry", type=Path)
    parser.add_argument("local_group_masks", type=Path)
    options = parser.parse_args()
    run(options.local_geometry, options.local_group_masks)
