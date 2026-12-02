"""Audit single-chip support for fixed 13-point native confirmation stencils."""

import argparse
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATES = ("20200824", "20200910")
RADII = (40, 80, 160)
WIDTHS = (64, 128, 256)
CENTER = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
SURROUND = ((-4, 0), (4, 0), (0, -4), (0, 4), (-3, -3), (-3, 3), (3, -3), (3, 3))


def read(path):
    return json.loads(path.read_bytes())


def neighborhoods(ratio):
    return np.asarray(CENTER + SURROUND, dtype=float) * ratio


def count_levels(support, widths=WIDTHS):
    values = np.asarray(support)
    if values.ndim != 1 or len(widths) == 1:
        values = values.sum(axis=0)
    return {str(w): int(n) for w, n in zip(widths, np.ravel(values), strict=True)}


def points_and_groups():
    clouds = [neighborhoods(r / 80) for r in RADII]
    offset, inv = np.unique(np.vstack(clouds), axis=0, return_inverse=True)
    groups = inv.reshape(len(clouds), -1)
    assert all(len(i) == 13 and np.array_equal(offset[i[0]], [0, 0]) for i in groups)
    return offset, groups


def load_calls(data, day, variant):
    if variant == "paired_prior":
        root = PUBLIC / "paired_dense_teacher"
        cut = read(root / "thresholds.json")["locks"]["ordinary"]["cal_recall80"]
        source = data / root.name / f"{day}_calls.npz"
        key = "ordinary"
    else:
        root = PUBLIC / "west_echo_only_route"
        cut = read(root / "results.json")["center_route_cut"]
        source = data / root.name / f"{day}_echo.npz"
        key = "full"
    with np.load(source, allow_pickle=False) as content:
        values = content[key]
    assert np.all(np.diff(values[:, 0]) <= 0)
    calls = values[values[:, 0] >= cut]
    assert np.array_equal(calls[:, 1:], calls[:, 1:].astype(int))
    return calls[:, 1:], float(cut)


def check_discrete(radar, params, centers, row, col, n, retained, nominal, counter):
    """Recompute all discrete pulse coordinates on an independently spaced sample."""
    ids = np.linspace(0, len(centers) - 1, min(19, len(centers)), dtype=int)
    r, c, mid = row[ids], col[ids], centers[ids]
    for j, span in enumerate(WIDTHS):
        times = mid[:, None] + np.arange(-span//2, span//2)
        physical = ((times >= 0) & (times < n)).all(axis=1)
        in_aperture = np.ones(len(ids), bool)
        for prm in params:
            geo = prm[0]
            pulse = geo.pulse(r)
            rng, _, _ = radar.phase_coordinates(prm, times, r[:, None], c[:, None])
            physical &= geo.valid(pulse, c) & ((rng >= 0) & (rng < 511)).all(axis=1)
            in_aperture &= (abs(times - pulse[:, None]) <= geo.aperture/2).all(axis=1)
        np.testing.assert_array_equal(physical, retained[ids, j])
        np.testing.assert_array_equal(physical & in_aperture, nominal[ids, j])
        counter += len(ids)
    return counter


def support_day(data, day, variant, radar, physical_locations):
    points, cut = load_calls(data, day, variant)
    off, group = points_and_groups()
    cn = group[0, 0]
    xy, _, _, forward = physical_locations(day, points)
    _, lon, lat, _ = physical_locations(day, (points[:, None, :] + off).reshape(-1, 2))
    lon = np.asarray(lon).reshape(len(points), -1)
    lat = np.asarray(lat).reshape(len(points), -1)
    files, inventory = radar.raw_paths(day)

    shape = (len(points), len(RADII), len(WIDTHS))
    best_chip = np.zeros(shape, bool)
    best_nominal = np.zeros(shape, bool)
    best_center = np.zeros((len(points), len(WIDTHS)), bool)
    any_chip = np.zeros(shape, bool)
    any_nominal = np.zeros(shape, bool)
    point_any = np.zeros((len(points), len(off), len(WIDTHS)), bool)
    point_nominal_any = np.zeros_like(point_any)
    best_width = np.zeros(len(points), int)
    best_margin = np.full(len(points), -np.inf)
    valid_checks = 0
    tree = cKDTree(xy)

    for _, n, _, _, xml in files.values():
        document = ET.parse(xml).getroot()
        params = tuple(radar.sensor_parameters(document, source, n) for source in radar.SAFE)
        geo = params[1][0]
        corners = np.column_stack(forward.transform(geo.longitudes, geo.latitudes))
        midpoint = corners.mean(axis=0)
        expand = np.linalg.norm(off, axis=1).max()*20 + 100
        radius = np.linalg.norm(corners - midpoint, axis=1).max() + expand
        idx = np.asarray(tree.query_ball_point(midpoint, radius), dtype=int)
        if not len(idx):
            continue
        # Invert every point rather than implying that the center crop covers its neighbors.
        r, c = radar.inverse_bilinear(geo, lat[idx].ravel(), lon[idx].ravel())
        straight = (r >= 0) & (c >= 0) & (r <= 511) & (c <= 511)
        support = np.zeros((len(r), len(WIDTHS)), bool)
        strict = np.zeros_like(support)
        if straight.any():
            rr, cc = r[straight], c[straight]
            centers = np.rint(geo.pulse(rr) + .5).astype(int)
            supported, nominal = radar.window_support(params, centers, rr, cc, n)
            # Integer pulses are checked directly on an evenly spaced sample of each chip.
            valid_checks = check_discrete(radar, params, centers, rr, cc, n,
                                          supported, nominal, valid_checks)
            support[straight], strict[straight] = supported, nominal
        r, c = r.reshape(len(idx), -1), c.reshape(len(idx), -1)
        support = support.reshape(len(idx), len(off), -1)
        strict = strict.reshape(len(idx), len(off), -1)
        single_chip = support[:, group, :].all(axis=2)
        single_strict = strict[:, group, :].all(axis=2)
        any_chip[idx] |= single_chip
        any_nominal[idx] |= single_strict
        point_any[idx] |= support
        point_nominal_any[idx] |= strict
        row, col = r[:, cn], c[:, cn]
        margin = np.minimum.reduce((row, col, 511.-row, 511.-col))
        center = support[:, cn, :]
        width = np.where(center[:, -1], 256, np.where(center[:, 0], 64, 0))
        pick = (width > 0) & ((width > best_width[idx]) |
                             ((width == best_width[idx]) & (margin > best_margin[idx])))
        k = idx[pick]
        best_width[k], best_margin[k] = width[pick], margin[pick]
        best_chip[k], best_nominal[k], best_center[k] = single_chip[pick], single_strict[pick], center[pick]

    split = point_any[:, group].all(axis=2)
    split_nominal = point_nominal_any[:, group].all(axis=2)
    for a, b in ((best_chip, any_chip), (any_chip, split), (best_nominal, any_nominal),
                 (any_nominal, split_nominal), (best_nominal, best_chip),
                 (any_nominal, any_chip), (split_nominal, split)):
        assert np.all(a <= b)
    assert all(np.all(mask[..., :-1] >= mask[..., 1:]) for mask in (any_chip, any_nominal))
    reports = {}
    for k, radius in enumerate(RADII):
        def stat(a):
            return count_levels(a[:,k,:].sum(axis=0))

        reports[str(radius)] = dict(selected_center_chip=stat(best_chip),
            any_one_chip=stat(any_chip), hybrid_per_point_upper=stat(split),
            selected_center_chip_nominal=stat(best_nominal),
            any_one_chip_nominal=stat(any_nominal),
            hybrid_per_point_nominal_upper=stat(split_nominal),
            rescued_by_reselecting_chip=stat(any_chip & ~best_chip),
            require_multiple_chips=stat(split & ~any_chip),
            unavailable_single_chip_even_at_64=int((~any_chip[:,k,0]).sum()))
    if variant == "paired_prior":
        previous = read(PUBLIC / "echo_focus_guard" / "results.json")["daily"][day]
        assert reports["80"]["selected_center_chip"]["256"] == previous["common_single_chip_256"]
        assert reports["80"]["selected_center_chip_nominal"]["256"] == previous["all_points_also_nominal_256"]
    return dict(selected_first_stage_cut=cut, candidates=len(points), native_bank=inventory,
                center_any=count_levels(point_any[:,cn,:].sum(axis=0)),
                center_nominal=count_levels(point_nominal_any[:,cn,:].sum(axis=0)),
                center_selected=count_levels(best_center.sum(axis=0)), radii=reports,
                direct_discrete_window_checks=valid_checks, used_ship_labels=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("--variant", choices=("paired_prior", "echo_only"), default="paired_prior")
    a = p.parse_args()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(a.project)
    sys.path.insert(0, str(PUBLIC / "west_complete_rd_fallback"))
    from extract_native import radar, physical_locations
    radar.scan.geolibs()
    result = {}
    for d in DATES:
        result[d] = support_day(a.data, d, a.variant, radar, physical_locations)
        print(d, result[d]["candidates"], result[d]["radii"]["80"], flush=True)
    (HERE / f"{a.variant}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
