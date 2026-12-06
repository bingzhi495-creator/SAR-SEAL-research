"""Compare focused dual-polarization peaks at fixed RD and displaced centers."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "baltic_44a7_focused_alarm_audit" / "study.py"
SPEC = importlib.util.spec_from_file_location("original_focused_audit", PARENT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
RADII = (75, 150)
DB = (6, 10)
SCORES = ("joint", "vv", "vh")
FILES = ("lock.json", "windows.json", "results.json")
MIN_CENTER_DISTANCE_M = 600
GRID_OFFSETS = np.arange(-40, 41)
DX, DY = (axis.ravel() for axis in np.meshgrid(GRID_OFFSETS, GRID_OFFSETS))


def contrasts(values, disk, ring, min_ring=128):
    common = np.isfinite(values).all(axis=(0, 2))
    search = disk & common
    background = ring & common
    n_disk, n_ring = int(search.sum()), int(background.sum())
    if n_disk < disk.sum() * .8 or n_ring < max(min_ring, ring.sum() * .5):
        return None
    baselines = np.quantile(values[:, background, :], .9, axis=1)
    delta = values[:, search, :] - baselines[:, None, :]
    per_band = delta.max(axis=1)
    return {"n_disk": n_disk, "n_ring": n_ring,
            "joint": delta.min(axis=2).max(axis=1).tolist(),
            "vv": per_band[:, 0].tolist(), "vh": per_band[:, 1].tolist()}


def grid_values(maps, xx, yy):
    bx, by = xx // 320, yy // 320
    values = np.full((len(xx), 2), np.nan)
    for tile in np.unique(np.column_stack((bx, by)), axis=0):
        raster = maps.get(tuple(tile))
        if raster is not None:
            keep = (bx == tile[0]) & (by == tile[1])
            values[keep] = raster[319 - yy[keep] % 320, xx[keep] % 320]
    return values


def utm(xs, ys):
    return audit.pilot.utm_positions(np.column_stack((xs, ys)))


def geometry(gx, gy):
    stride = audit.STRIDE
    xy = (np.asarray([gx, gy]) + .5) * stride
    center, = utm([xy[0]], [xy[1]])
    points = utm(xy[0] + DX * stride, xy[1] + DY * stride)
    distance = np.linalg.norm(points - center, axis=1)
    edge = (abs(DX) == GRID_OFFSETS.max()) | (abs(DY) == GRID_OFFSETS.max())
    if np.any(distance[edge] <= 275):
        raise ValueError("The background reaches the extraction boundary")
    steps = np.arange(1, 129)
    west = utm(xy[0] - steps * stride, np.full(len(steps), xy[1]))
    east = utm(xy[0] + steps * stride, np.full(len(steps), xy[1]))
    separation = np.minimum(np.linalg.norm(west - center, axis=1),
                            np.linalg.norm(east - center, axis=1))
    shift = int(steps[np.flatnonzero(separation >= MIN_CENTER_DISTANCE_M)[0]])
    annulus = (175 <= distance) & (distance <= 275)
    region = distance <= 275
    west_index = set(zip((DX[region] - shift).tolist(), DY[region].tolist()))
    origin_index = set(zip(DX[region].tolist(), DY[region].tolist()))
    if west_index & origin_index:
        raise ValueError("Translated full extraction regions overlap")
    return distance, annulus, shift


def measure(rows, maps, output):
    result = {}
    for row in rows:
        xy = audit.pilot.alarm_projection(row)
        gx, gy = np.floor(np.asarray(xy) / audit.STRIDE).astype(int)
        centers = {name: image for name, image in maps.items()
                   if np.isfinite(grid_values(image, np.asarray([gx]), np.asarray([gy]))).all()}
        if len(centers) != 1:
            raise ValueError("Expected a single focused source at every original center")
        (suffix, image), = centers.items()
        distance, annulus, shift = geometry(gx, gy)
        values = np.asarray([grid_values(image, gx + DX + move, gy + DY)
                             for move in (0, -shift, shift)])
        profiles = [contrasts(values, distance <= radius, annulus) for radius in RADII]
        result[row[1:5]] = suffix, profiles, shift

    if len(result) != len(rows):
        raise ValueError("Original alarm keys are not unique")
    digest = sha256(json.dumps(list(result.values()), separators=(",", ":"),
                               sort_keys=True).encode()).hexdigest()
    summary = {source: {radius: sum(s == source and v[i] is not None for s, v, _ in result.values())
                        for i, radius in enumerate(RADII)} for source in maps}
    audit.pilot.save(output / "windows.json", {
        "protocol_sha256": audit.digest(HERE / "PROTOCOL_ZH.md"),
        "before_ais": True,
        "contrast_profiles_sha256": digest,
        "alarm_count": len(rows),
        "common_support_by_source": summary,
        "min_control_displacement_utm_m": MIN_CENTER_DISTANCE_M,
        "control_grid_steps_range": [min(v[2] for v in result.values()),
                                      max(v[2] for v in result.values())],
    })
    return result


def quantiles(values):
    if len(values) == 0:
        return None
    return np.round(np.quantile(values, [0, .5, 1], axis=0), 5).tolist()


def summarize(entries):
    stats = {}
    for j, radius in enumerate(RADII):
        profiles = [values[j] for _, values, _ in entries if values[j] is not None]
        bands = {}
        for channel in SCORES:
            a = np.asarray([p[channel] for p in profiles]).reshape(-1, 3)
            delta = a[:, :1] - a[:, 1:]
            bands[channel] = dict(
                levels_dB=quantiles(a),
                origin_minus_controls_dB=quantiles(delta),
                origin_minus_stronger_control_dB=quantiles(delta.min(axis=1)),
                origin_strictly_beats_both=int((delta > 0).all(axis=1).sum()),
                strict_exceedance_by_arm={d: (a > d).sum(axis=0).tolist() for d in DB},
            )
        stats[radius] = dict(
            common_support=len(profiles),
            search_pixels_quantiles=quantiles([p["n_disk"] for p in profiles]),
            background_pixels_quantiles=quantiles([p["n_ring"] for p in profiles]), channels=bands)
    return stats


def report(rows, truth, features):
    pilot = audit.pilot
    distances = cdist(pilot.utm_positions([xy for _, xy in truth]),
                      pilot.utm_positions([pilot.alarm_projection(row) for row in rows]))
    for i, (key, _) in enumerate(truth):
        distances[i, [tuple(row[1:3]) != key for row in rows]] = np.inf
    results = {}
    for match_radius in pilot.RADII:
        matched = set(pilot.assignments(distances, match_radius).values())
        subsets = {"official_matched": sorted(matched),
                   "unassociated": [i for i in range(len(rows)) if i not in matched]}
        results[match_radius] = {}
        for role, indices in subsets.items():
            local = [features[rows[i][1:5]] for i in indices]
            results[match_radius][role] = dict(
                total=len(local), windows=summarize(local),
                per_source={source: sum(entry[0] == source for entry in local)
                            for source in sorted({v[0] for v in local})})
    return results


def run(geometry_path, chart, official_ais, output):
    def measure_before_reference(rows, maps, *_):
        return measure(rows, maps, output)

    lock = audit.pilot.save(output / "lock.json", {
        "protocol_sha256": audit.digest(HERE / "PROTOCOL_ZH.md"),
        "code_sha256": audit.digest(Path(__file__)),
        "parent_code_sha256": audit.digest(PARENT),
        "geometry_sha256": audit.digest(geometry_path),
        "parent_rd_location_sha256": audit.digest(audit.pilot.LOCATION / "locations.json"),
        "search_radii_utm_m": RADII,
        "background_annulus_utm_m": [175, 275],
        "min_control_displacement_utm_m": MIN_CENTER_DISTANCE_M,
        "diagnostic_levels_dB": DB,
        "formal_confirmation_scored": False,
    })
    with TemporaryDirectory(prefix="shift_parent_audit_", dir=HERE) as task:
        parent = Path(task)
        with patch.multiple(audit, alarm_features=measure_before_reference, report_audited=report):
            audit.run(geometry_path, chart, official_ais, parent)
        results = audit.pilot.read(parent / "results.json")
        focus = audit.pilot.read(parent / "focus.json")
    results.pop("focus_sha256")
    results.update(lock_sha256=lock, windows_sha256=audit.digest(output / "windows.json"),
                   actual_focus_byte_counts=focus["actual_focus_byte_counts"])
    audit.pilot.save(output / "results.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "chart", "official_ais"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--verify", action="store_true")
    opts = cli.parse_args()
    inputs = (opts.geometry, opts.chart, opts.official_ais)
    if opts.verify:
        with TemporaryDirectory(prefix="shift_control_repeat_", dir=HERE) as task:
            temp = Path(task)
            run(*inputs, temp)
            for name in FILES:
                if (temp / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs for {name}")
        audit.pilot.save(HERE / "verification.json",
                         {"byte_exact": {name: audit.digest(HERE / name) for name in FILES},
                          "formal_confirmation_scored": False})
    else:
        run(*inputs, HERE)
