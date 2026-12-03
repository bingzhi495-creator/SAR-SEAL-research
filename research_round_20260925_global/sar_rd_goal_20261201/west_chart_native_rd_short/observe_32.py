"""Replay the fixed chart/controls at 32 native VH pulses using the locked 64-pulse geometry."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

import numpy as np
from shapely import contains_xy

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "west_chart_native_rd_tiepoint" / "measure_native.py"
PULSES = 32


def site_support(mask, water, inner, ring):
    eligible = mask & water
    out = {
        "inner_water_fraction": float(water[inner].mean()),
        "ring_water_fraction": float(water[ring].mean()),
        "inner_supported_fraction": float(eligible[inner].mean()),
        "ring_supported_fraction": float(eligible[ring].mean()),
    }
    out["eligible"] = (min(out["inner_water_fraction"], out["ring_water_fraction"]) >= .90
                       and min(out["inner_supported_fraction"], out["ring_supported_fraction"]) >= .95)
    return out


def valid_signal(crop, frequency):
    """Coverage pass only. Do not compute FFTs or any contrast score."""
    interior = crop[:, 1:-1, :]
    central_energy = np.any(interior[:, :, 7:10] != 0, axis=(1, 2))
    guard_energy = np.any(interior[:, :, :5] != 0, axis=(1, 2)) | np.any(
        interior[:, :, -5:] != 0, axis=(1, 2))
    valid = (np.isfinite(crop).all(axis=(1, 2)) & np.isfinite(frequency)
             & central_energy & guard_energy)
    return np.where(valid, 1., np.nan)


def run(project, ocean, longitude, latitude):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    local = runpy.run_path(str(ENGINE))
    scan_product = local["scan_product"]
    module = scan_product.__globals__
    # run_path creates an isolated engine instance. The 64-pulse source and its receipt stay fixed.
    module.update(PULSES=PULSES, TAPER=np.hanning(PULSES)[None, :, None], contrasts=valid_signal)
    import measure as native
    import measure_tiepoint as grd
    import vh_reader as vh

    product = local["PRODUCTS"][0]
    angles = np.arange(8) * np.pi / 4
    origin = vh.utm(longitude, latitude, 31)
    centers = np.vstack([origin, origin + 350. * np.column_stack((np.cos(angles), np.sin(angles)))])
    axis = np.arange(-220, 221, local["GRID_M"])
    east, north = np.meshgrid(axis, axis)
    offsets = np.column_stack((east.ravel(), north.ravel()))
    distance = np.square(offsets).sum(axis=1)
    inner = distance <= 60**2
    ring = (distance >= 100**2) & (distance <= 220**2)
    keep = inner | ring
    offsets, inner, ring = offsets[keep], inner[keep], ring[keep]
    points = centers[:, None] + offsets[None]
    flat = points.reshape(-1, 2)
    lat, lon = vh.inverse_utm(flat, 31).T
    waters = contains_xy(grd.local_water(ocean, longitude, latitude), lon, lat).reshape(points.shape[:2])

    signals, coverage, stages = scan_product(project, native, vh, product, flat, lat, lon)
    support = np.isfinite(signals.reshape(waters.shape))
    preflight = [site_support(mask, water, inner, ring)
                 for mask, water in zip(support, waters, strict=True)]
    preflight_pass = preflight[0]["eligible"] and sum(item["eligible"] for item in preflight[1:]) >= 5
    report = {
        "product": product, "source_engine_sha256": sha256(ENGINE.read_bytes()).hexdigest(),
        "configuration": {"pulses": PULSES, "slant_columns": local["COLUMNS"], "polarization": "VH",
                          "search_radius_m": 60, "background_ring_m": [100, 220],
                          "grid_m": local["GRID_M"], "control_distance_m": 350,
                          "required_eligible_controls": 5, "min_water_fraction": .90,
                          "min_complete_finite_fraction": .95, "zero_padding": False},
        "coverage": coverage, "disk_cells": int(inner.sum()), "background_ring_cells": int(ring.sum()),
        "chart_stage_cells": {k: int(m[:len(offsets)][inner].sum()) for k, m in stages.items()
                              if k != "finite_positive_rd"},
        "chart_finite_nonzero": int(support[0, inner].sum()), "chart_preflight": preflight[0],
        "control_preflight": preflight[1:], "eligible_controls": sum(s["eligible"] for s in preflight[1:]),
        "passes_support_preflight": bool(preflight_pass),
        "rd_score_computed": bool(preflight_pass), "fixed_comparison": None,
        "coordinates_or_waveform_saved": False, "candidate_associations_used": False,
    }
    if preflight_pass:
        module["contrasts"] = local["contrasts"]
        scores, _, _ = scan_product(project, native, vh, product, flat, lat, lon)
        rd = [grd.measure_site(v, offsets, inner, ring, w)[0]
              for v, w in zip(scores.reshape(waters.shape), waters, strict=True)]
        chart_score = rd[0].get("standardized_peak")
        eligible = [item["standardized_peak"] for admission, item in zip(preflight[1:], rd[1:], strict=True)
                    if admission["eligible"] and "standardized_peak" in item]
        report["fixed_comparison"] = {
            "chart_standardized_peak": chart_score, "scorable_preflight_controls": eligible,
            "passes": (chart_score is not None and len(eligible) >= 5 and chart_score >= 8.
                       and chart_score > max(eligible)),
        }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("--chart-lon-lat", required=True, type=float, nargs=2)
    cli.add_argument("--report", required=True, type=Path)
    args = cli.parse_args()
    report = run(args.project, args.ocean, *args.chart_lon_lat)
    with args.report.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
