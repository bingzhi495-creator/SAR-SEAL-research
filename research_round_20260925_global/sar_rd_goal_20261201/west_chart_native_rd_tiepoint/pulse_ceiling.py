"""Audit available symmetric source pulses at the 29 fixed chart search locations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np

from measure_native import COLUMNS, GRID_M, PRODUCTS


def supported_pulses(geo, center, column, count):
    """Find the longest contiguous even window around the original half-pulse center."""
    half = min(center, count - center)
    if half < 1:
        return 0, 0
    k = np.arange(half)
    times = np.column_stack((center - 1 - k, center + k))
    time = geo.valid(times, column).all(axis=1)
    rect = geo.valid(times[..., None], column + np.arange(-(COLUMNS // 2), COLUMNS // 2 + 1))
    return tuple(int(2 * np.logical_and.accumulate(a).sum())
                 for a in (time, rect.all(axis=(1, 2))))


def check_product(project, native, vh, product, lat, lon, xy):
    date = product.split("_")[5][:8]
    source = vh.BASE.source_dir(project, date)
    pattern = re.compile(native.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    counts = np.zeros((len(xy), 2), dtype=int)
    for filename in sorted(source.glob("*-vh-*-VD_*_rescaled.npy")):
        match = pattern.fullmatch(filename.name)
        if match is None:
            raise ValueError("Unexpected OpenSAR chip filename")
        metadata = ElementTree.parse(filename.with_name(f"DB_OPENSAR_VD_{match[7]}.xml")).getroot()
        if metadata.findtext("SARData/SARProduct") != product:
            raise ValueError("Unexpected source acquisition")
        # Only the array header is used. Do not index the mapped waveform.
        raw = np.load(filename, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] != 512 or raw.dtype != np.complex64:
            raise ValueError("Unexpected recorded waveform shape or dtype")
        rows = len(raw)
        parameters = native.sensor_parameters(metadata, native.SAFE[1], rows)
        geo = parameters[0]
        corners = vh.utm(geo.longitudes, geo.latitudes, 31)
        middle = corners.mean(axis=0)
        radius = np.linalg.norm(corners - middle, axis=1).max() + 100
        use = np.flatnonzero(np.linalg.norm(xy - middle, axis=1) <= radius)
        if not len(use):
            continue
        rr, cc = native.inverse_bilinear(geo, lat[use], lon[use])
        within = (rr >= 0) & (rr <= 511) & (cc >= 0) & (cc <= 511)
        use, rr, cc = use[within], rr[within], cc[within]
        if not len(use):
            continue
        centers = np.rint(geo.pulse(rr) + .5).astype(int)
        column, _, _ = native.phase_coordinates(parameters, centers - .5, rr, cc)
        columns = np.rint(column).astype(int)
        for idx, center, col in zip(use, centers, columns, strict=True):
            counts[idx] = np.maximum(counts[idx], supported_pulses(geo, center, col, rows))
    return {"product": product, "fixed_search_disk_cells": len(xy),
            "center_slant_column": summarize(counts[:, 0]),
            "all_17_slant_columns": summarize(counts[:, 1])}


def summarize(n):
    return {"maximum": int(n.max()), "cells_at_least_16": int((n >= 16).sum()),
            "cells_at_least_32": int((n >= 32).sum()), "cells_at_least_64": int((n >= 64).sum())}


def run(project, longitude, latitude):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    import measure as native
    import vh_reader as vh

    axis = np.arange(-60, 61, GRID_M)
    east, north = np.meshgrid(axis, axis)
    offsets = np.column_stack((east.ravel(), north.ravel()))
    xy = vh.utm(longitude, latitude, 31) + offsets[np.square(offsets).sum(axis=1) <= 60**2]
    lat, lon = vh.inverse_utm(xy, 31).T
    with ThreadPoolExecutor(2) as ex:
        products = list(ex.map(lambda product: check_product(project, native, vh, product, lat, lon, xy),
                               PRODUCTS))
    return {"products": products, "waveform_values_read": False, "new_rd_scores_computed": False,
            "coordinates_persisted": False, "search_radius_m": 60, "grid_spacing_m": GRID_M}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--chart-lon-lat", required=True, type=float, nargs=2)
    cli.add_argument("--report", required=True, type=Path)
    args = cli.parse_args()
    output = run(args.project, *args.chart_lon_lat)
    with args.report.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
