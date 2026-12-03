"""Label-free support audit of same-acquisition Sentinel-1 ocean Doppler products."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from west_ocn_radial_background.source import PRODUCTS, read_variables
from west_repeat_pass_coherence.probe import ORIGINAL_HIGH, center_xy, read_calls
from early_reference import utm

COORDINATES = ("rvlLon", "rvlLat")
FEATURES = (
    "rvlRadVel", "rvlRadVelStd", "rvlDcObs", "rvlDcObsStd", "rvlDcGeo", "rvlDcMiss",
    "rvlIncidenceAngle", "rvlConfDcObs", "rvlLandFlag", "rvlUssX", "rvlUssY",
)
KEY_FEATURES = FEATURES[:6]
RANGE_M = 8_000
OFFSETS = RANGE_M * np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]])
MAX_DIST_M = 2500


def quantiles(values):
    clean = np.asarray(values)[np.isfinite(values)]
    return np.quantile(clean, [0.1, 0.5, 0.9]).tolist() if len(clean) else None


def product_cells(product, zone):
    fields, specs, source = read_variables(product, (*COORDINATES, *FEATURES))
    lon, lat = [fields[k] for k in COORDINATES]
    valid_locations = np.isfinite(lon) & np.isfinite(lat) & (abs(lon) <= 180) & (abs(lat) <= 90)
    if np.any(valid_locations):
        # Reject padded coordinate zero pairs. No audited product crosses the Gulf of Guinea origin.
        valid_locations &= (lon != 0) | (lat != 0)
    pts = utm(lon[valid_locations].astype(float), lat[valid_locations].astype(float), zone)
    data = {
        name: fields[name][valid_locations] if name in fields else np.full(len(pts), np.nan)
        for name in FEATURES
    }
    source.update(
        cells_with_coordinates=len(pts),
        native_grid_shape=list(lon.shape),
        fields={name: specs[name] for name in (*COORDINATES, *FEATURES) if name in specs},
    )
    return pts, data, source


def sample_products(products, zone, groups, *, offsets=OFFSETS):
    """Sample named N x 2 UTM centers on the OCN grids of a single acquisition."""
    with ThreadPoolExecutor(max_workers=2) as executor:
        cells = list(executor.map(lambda p: product_cells(p, zone), products))
    xy = np.concatenate([coordinate for coordinate, _, _ in cells])
    fields = {key: np.concatenate([data[key] for _, data, _ in cells]) for key in FEATURES}
    if not len(xy):
        raise ValueError("No geocoded OCN cells")
    tree = cKDTree(xy)
    records = {}
    for tag, centers in groups.items():
        sample = centers[:, None, :] + offsets
        distances, indexes = tree.query(sample)
        geographic = distances <= MAX_DIST_M
        if_water = fields["rvlLandFlag"][indexes] == 0
        measured = np.stack([np.isfinite(fields[name][indexes]) for name in KEY_FEATURES]).all(axis=0)
        ready = geographic & if_water & measured
        results = {name: np.where(ready, field[indexes], np.nan) for name, field in fields.items()}
        records[tag] = {
            "geographic": geographic,
            "is_water": geographic & if_water,
            "ready": ready,
            "distances_m": distances,
            "grid_index": indexes,
            **results,
        }
    return records, [item[2] for item in cells]


def summarize(record):
    ready = record["ready"]
    radial = record["rvlRadVel"]
    err = record["rvlRadVelStd"][:, 0]
    center = ready[:, 0]
    same = ready.all(axis=1)
    cellid = record["grid_index"]
    contrast = radial[same, :1] - radial[same, 1:]
    relative = np.abs(radial[:, 0]) / np.where(err > 0, err, np.nan)
    return {
        "original_high_candidates": len(ready),
        "near_geometry_center_east_north_west_south": record["geographic"].sum(axis=0).tolist(),
        "near_water_center_east_north_west_south": record["is_water"].sum(axis=0).tolist(),
        "common_geophysical_center_east_north_west_south": ready.sum(axis=0).tolist(),
        "all_five_common": int(same.sum()),
        "distinct_ocean_cells_at_center": int(len(np.unique(cellid[center, 0]))),
        "distinct_shift_cells_in_common_rows": (cellid[same, :1] != cellid[same, 1:]).sum(axis=0).tolist(),
        "candidate_to_ocean_cell_distance_m_p10_p50_p90": quantiles(record["distances_m"][center, 0]),
        "radial_velocity_m_s_p10_p50_p90": quantiles(radial[center, 0]),
        "estimated_radial_velocity_std_m_s_p10_p50_p90": quantiles(err),
        "absolute_rvl_over_product_std_p10_p50_p90": quantiles(relative),
        "absolute_center_shift_radial_difference_by_direction_m_s_p10_p50_p90": [
            quantiles(abs(contrast[:, i])) for i in range(contrast.shape[1])
        ],
        "doppler_dc_observed_hz_p10_p50_p90": quantiles(record["rvlDcObs"][:, 0]),
        "doppler_dc_geo_hz_p10_p50_p90": quantiles(record["rvlDcGeo"][:, 0]),
        "doppler_dc_miss_hz_p10_p50_p90": quantiles(record["rvlDcMiss"][:, 0]),
        "stokes_drift_vector_ready_center": int(
            (np.isfinite(record["rvlUssX"][:, 0]) & np.isfinite(record["rvlUssY"][:, 0])).sum()
        ),
    }


def measure_day(data, project, day):
    scopes = ("full", "sub") if day in ("20200824", "20200910") else ("full",)
    inputs = {scope: read_calls(data, project, day, scope) for scope in scopes}
    zone = inputs["full"][1]
    centers = {
        scope: center_xy(calls[calls[:, 0] >= ORIGINAL_HIGH], origin)
        for scope, (calls, _, origin) in inputs.items()
    }
    records, receipt = sample_products(PRODUCTS[day], zone, centers)
    return {"source": receipt, "coverage": {scope: summarize(record) for scope, record in records.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--days", nargs="+", choices=PRODUCTS, default=list(PRODUCTS))
    parser.add_argument("--output", type=Path, default=ROOT / "measurement.json")
    args = parser.parse_args()
    days = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        tasks = {executor.submit(measure_day, args.data, args.project, day): day for day in args.days}
        for future in as_completed(tasks):
            day = tasks[future]
            days[day] = future.result()
            print(day, days[day]["coverage"]["full"]["common_geophysical_center_east_north_west_south"], flush=True)
            summary = {
                "days": days,
                "requested_days": args.days,
                "total_public_range_bytes": sum(s["read_bytes"] for d in days.values() for s in d["source"]),
                "candidate_score_cut": float(ORIGINAL_HIGH),
                "ocean_cell_maximum_distance_m": MAX_DIST_M,
                "offsets_m": OFFSETS.tolist(),
                "reference_labels_opened": False,
                "formal_confirmation_scored": False,
            }
            args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
