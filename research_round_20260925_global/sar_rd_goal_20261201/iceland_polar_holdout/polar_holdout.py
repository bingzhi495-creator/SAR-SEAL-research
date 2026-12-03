"""Check compact VV/VH phase and localization transfer on one measured Iceland crop."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
from scipy.stats import spearmanr
from shapely import contains_xy

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRODUCT = "S1A_IW_SLC__1SDV_20200706T074222_20200706T074242_033331_03DC92_2526"
RC_REVISION = "e90a0c0465cfb8484b4f356ef968d976054f453a"
SIZE = 128
DELTA = np.arange(-SIZE, SIZE)
TAPER = np.hanning(SIZE)
RANGES = (120, 200, 240)
sys.path[:0] = [str(PUBLIC / name) for name in (
    "west_chart_grd_tiepoint", "west_seed_consensus", "west_nested_rd_observability")]


def tracks(radar, parameter, lat, lon, clock, centre):
    geom, *_ = parameter
    row, col = radar.inverse_bilinear(geom, lat, lon)
    ranges, _, _ = radar.phase_coordinates(parameter, clock[None], row[:, None], col[:, None])
    lo = np.floor(ranges).astype(int)
    frac = ranges - lo
    valid = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
    valid &= ((0 <= lo) & (lo < 511) & geom.valid(clock[None], lo)
              & geom.valid(clock[None], lo + 1)).all(axis=1)
    _, freq, curvature = radar.phase_coordinates(parameter, centre - .5, row, col)
    height = clock - (centre - .5)
    phase = height[None] * freq[:, None] + .5 * height[None] ** 2 * curvature[:, None]
    return valid, lo, frac, phase


def extract(raw, clock, lo, frac, phase):
    samples = (1 - frac) * raw[clock[None], lo] + frac * raw[clock[None], lo + 1]
    return samples * np.exp(-2j * np.pi * phase)


def coherent_score(x):
    energy = np.sum(abs(x) ** 2 * TAPER ** 2, axis=-1)
    return abs(np.sum(x * TAPER, axis=-1)) ** 2 / (SIZE * energy)


def cross_moment(a, b):
    a, b = a * TAPER, b * TAPER
    denominator = np.sqrt(np.sum(abs(a) ** 2, axis=-1) * np.sum(abs(b) ** 2, axis=-1))
    return np.sum(a * np.conj(b), axis=-1) / denominator


def change_summary(earlier, later):
    angle = abs(np.angle(later * np.conj(earlier))) * 180 / np.pi
    return {
        "common_points": len(angle),
        "earlier_median_coherence": float(np.median(abs(earlier))),
        "later_median_coherence": float(np.median(abs(later))),
        "median_phase_change_deg": float(np.median(angle)),
        "phase_change_p90_deg": float(np.quantile(angle, .90)),
    }


def localization(score_a, score_b, points):
    a, b = int(np.argmax(score_a)), int(np.argmax(score_b))
    distance = float(np.linalg.norm(points[a] - points[b]))
    return {
        "peak_to_peak_m": distance,
        "within_m": {str(r): distance <= r for r in RANGES},
        "early_peak_rank_in_late_window": int(1 + (score_b > score_b[a]).sum()),
        "early_peak_late_score_fraction_of_late_best": float(score_b[a] / score_b[b]),
        "spearman_all_shared_cells": float(spearmanr(score_a, score_b).statistic),
    }


def run(project, ocean):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    import measure as radar
    from measure_tiepoint import local_water
    from early_reference import inverse_utm, utm

    vv_dir = project / "later_polar_transfer/private/20200706/native_vv"
    vv, = vv_dir.glob("*.npy")
    src = project / "third_development_signal/additional/20200706/private/native"
    vh, = src.glob(f"*-vh-*-VD_{vv.stem}_rescaled.npy")
    header = ElementTree.parse(src / f"DB_OPENSAR_VD_{vv.stem}.xml").getroot()
    assert header.findtext("SARData/SARProduct") == PRODUCT
    assert header.findtext("SARData/SLCSwath") == "1"
    raws = [np.load(p, mmap_mode="r", allow_pickle=False) for p in (vv, vh)]
    assert raws[0].shape == raws[1].shape and raws[0].shape[1] == 512
    assert raws[0].dtype == raws[1].dtype == np.complex64
    rows = len(raws[0])
    params = [radar.sensor_parameters(header, folder, rows) for folder in radar.SAFE]
    latitude, longitude = params[0][0].safe_geo(255.5, 255.5)
    assert all(np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=0)
               for a, b in zip(params[0][1:], params[1][1:], strict=True))
    for slant, polarization in zip(params, ("VV", "VH"), strict=True):
        xml = ElementTree.parse(slant[0].safe_path)
        assert xml.findtext(".//adsHeader/polarisation") == polarization
        center_lat, center_lon = slant[0].safe_geo(255.5, 255.5)
        assert (center_lat, center_lon) == (latitude, longitude)
    origin = utm(longitude, latitude, 28)
    axis = np.arange(-240, 241, 60)
    x, y = np.meshgrid(axis, axis)
    offsets = np.column_stack((x.ravel(), y.ravel()))
    lat, lon = inverse_utm(origin + offsets, 28).T
    water = contains_xy(local_water(ocean, longitude, latitude), lon, lat)
    center = int(np.rint(params[0][0].pulse(255.5) + .5))
    clock = center + DELTA
    assert clock.min() >= 0 and clock.max() < rows
    views = [tracks(radar, p, lat, lon, clock, center) for p in params]
    matches = (np.max(abs(views[0][1] - views[1][1])),
               np.max(abs(views[0][2] - views[1][2])),
               np.max(abs(views[0][3] - views[1][3])))
    common = water & views[0][0] & views[1][0]
    if not common.any():
        raise ValueError("The fixed public stencil has no common measured water sample")
    traces = [extract(raw, clock, *(v[common] for v in view[1:]))
              for raw, view in zip(raws, views, strict=True)]
    assert all(np.isfinite(t).all() and (abs(t).sum(axis=1) > 0).all() for t in traces)
    first, second = (tuple(a[:, s] for a in traces)
                     for s in (slice(0, SIZE), slice(SIZE, 2 * SIZE)))
    first_scores = [coherent_score(t) for t in first]
    second_scores = [coherent_score(t) for t in second]
    comparisons = {f"{n1}_early_to_{n2}_heldout": localization(a, b, offsets[common])
                   for n1, a in zip(("vv", "vh"), first_scores, strict=True)
                   for n2, b in zip(("vv", "vh"), second_scores, strict=True)}
    correspondence = np.full(len(common), -1, dtype=int)
    correspondence[common] = np.arange(common.sum())
    key = np.flatnonzero(common & common[::-1] & (abs(offsets).sum(axis=1) > 0))
    original = correspondence[key]
    reversed_positions = correspondence[len(common) - 1 - key]
    phases = {
        "same_position": change_summary(cross_moment(first[0][original], first[1][original]),
                                        cross_moment(second[0][original], second[1][original])),
        "reversed_vh_position": change_summary(cross_moment(first[0][original], first[1][reversed_positions]),
                                               cross_moment(second[0][original], second[1][reversed_positions])),
    }
    return {
        "scene": "South Iceland coast, open water; one ordinary public example",
        "focused_parent_product": PRODUCT, "swath": "IW1", "opensar_revision": RC_REVISION,
        "native_shape": list(raws[0].shape), "recorded_source_bytes_each": [vv.stat().st_size, vh.stat().st_size],
        "pri_s": 1 / params[0][1], "slant_spacing_m": params[0][2],
        "disjoint_windows": 2, "native_pulses_per_window": SIZE, "grid_points": len(common),
        "ocean_points": int(water.sum()), "points_with_both_windows_and_channels": int(common.sum()),
        "vv_vh_validity_disagreement_points": int(np.count_nonzero(views[0][0] ^ views[1][0])),
        "maximum_vv_vh_geometry_differences": dict(zip(
            ("integer_column", "fractional_column", "phase_cycles"), map(float, matches), strict=True)),
        "interpolated_complex_samples_per_channel": int(traces[0].size),
        "paired_localization": comparisons, "differential_phase": phases,
        "reciprocal_disjoint_apertures": True, "new_network_waveform_bytes": 0,
        "identities_read_or_coordinates_persisted": False, "engineering_scoring": False,
        "protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = run(args.project, args.ocean)
    with args.out.open("x", encoding="utf8", newline="\n") as fout:
        json.dump(result, fout, indent=2, allow_nan=False)
        fout.write("\n")
