"""Model the Baltic raw slant-range support on public same-take water geometry."""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from shapely import contains_xy, make_valid
from shapely.geometry import shape
from shapely.ops import unary_union

from coverage import DOMAIN, HERE, POLAND, Reader, WFS_OPTIONS, equal_area, focused, km2, marine_polygon, stamp

ORBIT = ("https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/"
         "S1A_OPER_AUX_POEORB_OPOD_20250813T070625_V20250723T225942_20250725T005942.EOF")
ECEF_RADIUS = 6378137.0
ECEF_E2 = 6.6943799901413165e-3
SLANT_STEP_M = 299792458.0 / 2
DEGREE_STEP = .01
MARGINS = (-2000., 0., 2000.)
SELECT_KM2 = 3800
ORBIT_BYTES = (1014000, 1145999)


def official_orbit():
    lo, hi = ORBIT_BYTES
    for attempt in range(3):
        try:
            with requests.get(ORBIT, headers={"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"},
                              auth=lambda r: r, stream=True, timeout=(6, 9)) as response:
                host = urlparse(response.url).hostname
                code = response.headers.get("Content-Range", "")
                if (host not in ("s1-orbits.s3.amazonaws.com", "s1-orbits.s3.us-west-2.amazonaws.com") or response.status_code != 206
                        or not code.startswith(f"bytes {lo}-{hi}/")):
                    raise OSError("Official orbit did not deliver the specified exact public range")
                blob = response.raw.read(hi - lo + 1)
                if len(blob) != hi - lo + 1:
                    raise OSError("Truncated orbit byte range")
                break
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == 2:
                raise OSError(f"Official orbit transport error: {type(exc).__name__}") from None
            sleep(.25 * (attempt + 1))
    nodes = [ET.fromstring(b) for b in re.findall(rb"<OSV>.*?</OSV>", blob, re.S)]
    records = []
    for node in nodes:
        text = node.findtext("UTC").removeprefix("UTC=")
        t = stamp(text + "+00:00")
        if not (stamp("2025-07-24T04:59:10+00:00") <= t <= stamp("2025-07-24T05:01:10+00:00")):
            continue
        assert node.findtext("Quality") == "NOMINAL"
        assert int(node.findtext("Absolute_Orbit")) == 60221
        x = [float(node.findtext(k)) for k in ("X", "Y", "Z")]
        v = [float(node.findtext(k)) for k in ("VX", "VY", "VZ")]
        records.append((t, x, v))
    if len(records) < 8:
        raise ValueError("Could not read official state vectors around all radar packet windows")
    start = records[0][0]
    duration = [(x[0] - start).total_seconds() for x in records]
    if not np.all(np.diff(duration) == 10):
        raise ValueError("Official orbit support is discontinuous")
    interpolation = CubicHermiteSpline(duration, [x[1] for x in records], [x[2] for x in records], extrapolate=False)

    def position(time):
        out = interpolation((time - start).total_seconds())
        if not np.isfinite(out).all():
            raise ValueError("Pulse time outside public precise orbit")
        return out

    return position, {"orbit_https": ORBIT, "orbit_transport_received_bytes": len(blob),
                      "orbit_content_range": code, "orbit_vectors_used": len(records),
                      "trajectory_utc": [start.isoformat(), records[-1][0].isoformat()]}


def geographic_cells(bounds):
    lo_x, lo_y, hi_x, hi_y = bounds
    x = np.arange(np.floor(lo_x / DEGREE_STEP), np.ceil(hi_x / DEGREE_STEP)) * DEGREE_STEP + DEGREE_STEP / 2
    y = np.arange(np.floor(lo_y / DEGREE_STEP), np.ceil(hi_y / DEGREE_STEP)) * DEGREE_STEP + DEGREE_STEP / 2
    xx, yy = np.meshgrid(x, y)
    positions = np.stack((xx.ravel(), yy.ravel()), axis=1)
    lam, phi = np.deg2rad(positions).T
    n = ECEF_RADIUS / np.sqrt(1 - ECEF_E2 * np.sin(phi)**2)
    ecef = np.column_stack((n * np.cos(phi) * np.cos(lam), n * np.cos(phi) * np.sin(lam),
                            (1 - ECEF_E2) * n * np.sin(phi)))
    h = DEGREE_STEP / 2
    sw = equal_area(positions - h)
    ne = equal_area(positions + h)
    areas = np.prod(ne - sw, axis=1) / 1e6
    return positions, ecef, areas


def analyze_group(group, polygon, points, ecef, position):
    here = np.flatnonzero(contains_xy(polygon, points[:, 0], points[:, 1]))
    first, last = stamp(group["first_utc"]), stamp(group["last_utc"])
    times = (first, first + (last - first) / 2, last)
    ranges = np.stack([np.linalg.norm(ecef[here] - position(t), axis=1) for t in times])
    lo, hi = group["uncalibrated_zero_lag_slant_m"], group["uncalibrated_last_lag_slant_m"]
    masks = [here[(ranges.min(axis=0) >= lo - margin) & (ranges.max(axis=0) <= hi + margin)] for margin in MARGINS]
    previous = []
    if group["group"] == 10:
        # Previously decoded chunk starts: range bin 2 * 2466 plus 511 valid correlation lags.
        observed_first, observed_last = 2 * 2466, 2 * 2466 + 511
        last = first + timedelta(seconds=31 * group["pri_seconds"])
        prior = np.stack([np.linalg.norm(ecef[here] - position(t), axis=1) for t in (first, last)])
        rr0 = lo + SLANT_STEP_M * observed_first / group["fast_time_hz"]
        rr1 = lo + SLANT_STEP_M * observed_last / group["fast_time_hz"]
        previous = here[(prior.min(axis=0) >= rr0) & (prior.max(axis=0) <= rr1)].tolist()
    return here, masks, previous


def pick_groups(polish):
    remaining = dict(polish)
    chosen = []
    merged = unary_union([])
    while remaining and km2(merged) < SELECT_KM2:
        new = max(remaining, key=lambda g: (km2(remaining[g].difference(merged)), -g))
        merged = merged.union(remaining.pop(new))
        chosen.append({"group": new, "nominal_polish_union_km2": km2(merged)})
    return chosen


def run(ocean_path):
    state = json.loads((HERE / "coverage.json").read_bytes())
    primary = [g for g in state["groups"] if g["full_declared_pulse_count_for_swath"]
               and g["catalog_match_basis"].startswith("exact")]
    reader = Reader()
    official = {a["id"]: a for a in focused(reader)}
    poland = make_valid(shape(reader.json(POLAND, 800_000, params=WFS_OPTIONS)["features"][0]["geometry"]))
    ocean = marine_polygon(json.loads(ocean_path.read_bytes()), DOMAIN)
    marine = {g["group"]: official[g["slc_burst"]]["polygon"].intersection(ocean) for g in primary}
    course = unary_union(list(marine.values()))
    pts, xyz, area = geographic_cells(course.bounds)
    national = contains_xy(poland, pts[:, 0], pts[:, 1])
    orbit, receipt = official_orbit()
    merged = [set() for _ in MARGINS]
    declared = set()
    measured_sample = []
    per_group = []
    for group in primary:
        entry, support, previous = analyze_group(group, marine[group["group"]], pts, xyz, orbit)
        declared.update(entry)
        for j, cells in enumerate(support):
            merged[j].update(cells)
        if previous:
            measured_sample = previous
        per_group.append({"group": group["group"], "grid_nominal_marine_km2": float(area[entry].sum()),
                          "raw_nominal_slant_overlap_km2": float(area[support[1]].sum())})

    def area_summary(ids):
        ids = np.array(sorted(ids), dtype=int)
        return {"any_marine_km2": round(float(area[ids].sum()), 5),
                "polish_marine_km2": round(float(area[ids[national[ids]]].sum()), 5)}

    return {"public_orbit": receipt, "coarse_grid_step_degree": DEGREE_STEP,
            "slope_nominal_range_margin_m": list(MARGINS),
            "affine_azimuth_beam_or_focus_mask_applied": False,
            "ocean_nominal_cell_support": area_summary(declared),
            "model_range_compatible_by_margin": [area_summary(ids) for ids in merged],
            "previous_group10_raw_window_range_compatibility": area_summary(measured_sample),
            "area_only_nominal_polish_selection": pick_groups({i: g.intersection(poland) for i, g in marine.items()}),
            "actual_measured_detection_area_km2": None, "formal_confirmation_scored": False,
            "per_group": per_group}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocean_path", type=Path)
    args = parser.parse_args()
    result = run(args.ocean_path)
    (HERE / "range_support.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    print({k: v for k, v in result.items() if k != "per_group"}, flush=True)
