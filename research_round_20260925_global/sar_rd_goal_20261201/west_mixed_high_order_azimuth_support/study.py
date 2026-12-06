"""Paired native-crop and same-pass GRD geometry on the exact West mixed point."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from pyproj import Transformer
import requests


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent

ORDERS = (1, 2, 3)
DAYS = ("20200824", "20200910")
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
MIN_CELLS = 16
WINDOW = np.array([(r, c) for r in range(-6, 7) for c in range(-6, 7)])
CHILD = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])


def read(path):
    return json.loads(path.read_bytes())


def windows(cells, offset):
    """Build [candidate, order, axis, sign, cell, (row, column)]."""
    east, north = offset.T
    axes = np.stack([np.column_stack((-north, east)), np.column_stack((-east, -north))], axis=1)
    step = np.rint(axes[:, None] * np.asarray(ORDERS)[None, :, None, None] / 20.).astype(int)
    center = cells[:, None, None, None] + step[:, :, :, None] * np.array([1, -1])[None, None, None, :, None]
    return center[..., None, :] + WINDOW


def projected(cells, origin):
    return origin + 20. * (cells[..., ::-1] + .5) * [1., -1.]


def native_support(image, cells):
    """Require all four original 10 m observation bits, including possible land."""
    flat = cells.reshape(-1, 2)
    supported = np.zeros(len(flat), dtype=bool)
    inside = np.all((flat >= 0) & (flat < np.asarray(image.shape[:2]) // 2), axis=1)
    chosen = np.flatnonzero(inside)
    row, col = (2 * flat[chosen]).T
    supported[chosen] = (image[row[:, None] + CHILD[0], col[:, None] + CHILD[1], 0] > 0).all(axis=1)
    return supported.reshape(cells.shape[:-1])


def grd_annotation(asset, raster):
    url = raster["public_asset"](asset["annotation"], asset["product"], "annotation/iw-vh.xml")
    routes = (url, url.replace("sentinel-s1-l1c.s3.eu-central-1.amazonaws.com",
                               "s3.eu-central-1.amazonaws.com/sentinel-s1-l1c"))
    statuses = []
    with requests.Session() as session:
        session.headers["Accept-Encoding"] = "identity"
        for address in routes:
            try:
                with session.get(address, stream=True, timeout=(5, 14), allow_redirects=False) as response:
                    statuses.append(response.status_code)
                    if response.status_code != 200:
                        continue
                    declared = int(response.headers["Content-Length"])
                    if not 0 < declared <= raster["ANNOTATION_LIMIT"]:
                        raise ValueError("Unexpected public VH annotation size")
                    body = response.raw.read(declared)
                    if len(body) != declared:
                        raise OSError("Truncated public VH annotation")
                    return raster["RasterGeometry"](body), dict(bytes=len(body), product=asset["product"], status=statuses)
            except (requests.RequestException, OSError):
                continue
    return None, dict(bytes=0, product=asset["product"], status=statuses)


def gridded_support(geometry, points, zone):
    """Check coordinates against the annotation grid, without reading measurement DN."""
    transform = Transformer.from_crs(32600 + zone, 4326, always_xy=True).transform
    flat = points.reshape(-1, 2)
    lon, lat = transform(*flat.T)
    rc = geometry.pixel(np.column_stack((lat, lon)))
    valid = (np.isfinite(rc).all(axis=1) & (rc >= 3).all(axis=1)
             & (rc <= np.asarray(geometry.shape) - 4).all(axis=1))
    return valid.reshape(points.shape[:-1])


def summarize(mask, role, site, geometry):
    # Align relative windows with the same sign and sample index on both axes.
    counts = mask.all(axis=2).sum(axis=-1)
    common = counts >= MIN_CELLS
    any_axis = (mask.sum(axis=-1) >= MIN_CELLS).any(axis=-1)

    def tally(keep):
        result = {name: int((role[keep] == name).sum()) for name in ROLES}
        return result

    result = {}
    for name, select in (("all", np.ones(len(role), bool)), ("outside_facility_50m", ~site),
                         ("inside_facility_50m", site)):
        row = dict(all=tally(select), geometry=tally(select & geometry), per_order={})
        for j, order in enumerate(ORDERS):
            row["per_order"][str(order)] = dict(
                true_axis=tally(select & any_axis[:, j, 0]),
                rotated_axis=tally(select & any_axis[:, j, 1]),
                common_any_sign=tally(select & common[:, j].any(axis=1)),
                common_both_signs=tally(select & common[:, j].all(axis=1)),
                support_cells_per_axis=int(np.where(common[select, j], counts[select, j], 0).sum()))
        row["any_high_order_common"] = tally(select & common[:, 1:].any(axis=(1, 2)))
        row["only_high_order_common"] = tally(select & common[:, 1:].any(axis=(1, 2))
                                               & ~common[:, 0].any(axis=1))
        result[name] = row
    return result


def exact_geometry(data, project, day, calls, api, burst, assignment_type):
    view, _, stream = burst["iterate"](data, project, day, api)
    assignment = assignment_type(len(view.xy))
    for chart, _, params, indexes, coord, margin, lower, upper, _, _ in stream:
        assignment.retain(view, chart, params, indexes, coord, margin, lower, upper)
    source, rows = next((source, rows) for scope, source, rows in burst["scope_indexes"](view) if scope == "full")
    keys = {tuple(row[1:]): idx for row, idx in zip(source, rows, strict=True)}
    i = np.asarray([keys[tuple(call[1:])] for call in calls])
    return assignment.offset[i], assignment.width[0, i] > 0


def run(project, data):
    initial_path = sys.path.copy()
    initial_modules = set(sys.modules)
    replay = runpy.run_path(str(PUBLIC / "west_mixed_exact_cross_track_replay/study.py"))["replay"]
    baseline = read(PUBLIC / "west_mixed_bathymetry_recheck/results.json")["by_day"]
    assets = read(PUBLIC / "west_grd_novelty/sources.json")
    phases, scenes, _ = replay(project, data, data / "west_opposite_track_measure_tmp")
    rank = scenes["historical"]["scoring"][0]
    prox = runpy.run_path(str(PUBLIC / "west_residual_reference_subtypes/facility.py"))
    catalog = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
    catalog["catalogue"].__globals__["get"] = prox["read_json"]
    sites = {}
    for day in DAYS:
        frame = scenes["historical"][day]
        site, _ = prox["measure_sites"](catalog, rank, project, data, day, frame["calls"])
        sites[day] = site["site50"]
        found = Counter(frame["role"][~sites[day]])
        if found != Counter(baseline[day]["outside_facility_by_role"]):
            raise ValueError("Facility-outside role counts changed in the exact replay")

    # Two historical standalone chains import modules with generic names (e.g. measure).
    # Restore standalone resolution between chains without retaining any candidate file.
    sys.path[:] = initial_path
    for name in set(sys.modules) - initial_modules:
        module_file = getattr(sys.modules[name], "__file__", None)
        if module_file and (PUBLIC in Path(module_file).parents or project in Path(module_file).parents):
            del sys.modules[name]
    burst = runpy.run_path(str(PUBLIC / "west_burst_dual_look/burst_coverage.py"))
    assignment_type = runpy.run_path(str(PUBLIC / "west_azimuth_ambiguity/geometry.py"))["Assignment"]
    native = burst["native"]
    api = native.bind(project)
    raster = runpy.run_path(str(PUBLIC / "west_grd_novelty/raster.py"))
    with ThreadPoolExecutor(max_workers=2) as work:
        annotation = {day: work.submit(grd_annotation, assets[day]["groups"][-1][0], raster) for day in DAYS}
        result = {}
        for day in DAYS:
            frame = scenes["historical"][day]
            calls, role = frame["calls"], frame["role"]
            offset, geom = exact_geometry(data, project, day, calls, api, burst, assignment_type)
            coords = windows(calls[:, 1:].astype(int), offset)
            prior_mosaic = native.ordinary(data / "dense_later_replay" / day / "cells10.npy")
            mask = native_support(np.load(prior_mosaic, mmap_mode="r", allow_pickle=False), coords)
            mask &= geom[:, None, None, None, None]
            magnitudes = np.linalg.norm(offset[geom], axis=1)
            record = dict(native_pre_water_mosaic=summarize(mask, role, sites[day], geom),
                          first_order_offset_metres_min_max=[float(magnitudes.min()), float(magnitudes.max())])
            geo, grd = annotation[day].result()
            record["grd_vh_annotation"] = grd
            if geo is not None:
                structural = gridded_support(geo, projected(coords, frame["origin"]), frame["zone"])
                structural &= geom[:, None, None, None, None]
                record["grd_vh_annotation_geometry_only"] = summarize(structural, role, sites[day], geom)
            result[day] = record
            print(day, "native geometry", int(geom.sum()), "of", len(calls), "annotation", grd["bytes"], flush=True)
    return dict(hist_phases={phase: value["baseline"] for phase, value in phases.items()},
                independent_native_and_grd_support=True, common_relative_cells_per_sign=MIN_CELLS,
                square_centres_span_metres=240, square_sample_spacing_metres=20,
                orders=list(ORDERS), distinct_power_samples_read=0, grd_measurement_bytes=0,
                detection_thresholds_changed=False, formal_confirmation_scored=False,
                historical_only=True, by_day=result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (json.dumps(run(args.project, args.data), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    file = HERE / "results.json"
    if args.check:
        if output != file.read_bytes():
            raise ValueError("Independent replay differs from the saved aggregate")
    else:
        file.write_bytes(output)
