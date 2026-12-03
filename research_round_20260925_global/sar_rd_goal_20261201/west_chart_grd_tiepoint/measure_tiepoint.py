"""Test one independently charted location using public local Sentinel-1 GRD windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from shapely import contains_xy, make_valid
from shapely.geometry import box, shape
from shapely.ops import unary_union


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [
    str(PUBLIC / "west_current_grd_support"),
    str(PUBLIC / "west_public_clutter_corroboration"),
]
from observe import utm_31n
from raster_fast import FastGRD, HOST, inverse_utm

PRODUCTS = (
    "S1A_IW_GRDH_1SDV_20200707T052152_20200707T052221_033344_03DD04_D9CB",
    "S1A_IW_GRDH_1SDV_20200712T053001_20200712T053030_033417_03DF47_7015",
    "S1A_IW_GRDH_1SDV_20200724T053002_20200724T053031_033592_03E4A8_3B8B",
    "S1A_IW_GRDH_1SDV_20200824T052155_20200824T052224_034044_03F3B6_6212",
    "S1A_IW_GRDH_1SDV_20200910T053004_20200910T053033_034292_03FC65_77DE",
)
IMAGE_BYTE_CAP = 4 * 1024**2
CONTROL_DISTANCE_M = 350
GRID_M = 10
MINIMUM_VALID_FRACTION = .95
MINIMUM_WATER_FRACTION = .90
MINIMUM_SCORE = 8.
MAX_REPEAT_DRIFT_M = 50.


def local_water(json_path, longitude, latitude):
    vicinity = box(longitude - .03, latitude - .03, longitude + .03, latitude + .03)
    features = json.loads(json_path.read_bytes())["features"]
    polygons = [p for feature in features for p in shape(feature["geometry"]).geoms
                if vicinity.intersects(p.envelope)]
    if not polygons:
        raise ValueError("Natural Earth ocean has no support near the chart location")
    return make_valid(unary_union(polygons)).intersection(vicinity)


def measure_site(values, offsets, inner, ring, water):
    valid = water & np.isfinite(values)
    support = {
        "inner_water_fraction": float(water[inner].mean()),
        "ring_water_fraction": float(water[ring].mean()),
        "inner_finite_water_fraction": float(valid[inner].mean()),
        "ring_finite_water_fraction": float(valid[ring].mean()),
    }
    if (min(support["inner_water_fraction"], support["ring_water_fraction"]) < MINIMUM_WATER_FRACTION
            or min(support["inner_finite_water_fraction"],
                   support["ring_finite_water_fraction"]) < MINIMUM_VALID_FRACTION):
        return support, None
    pool, background = values[inner & valid], values[ring & valid]
    median = np.median(background)
    mad = np.median(np.abs(background - median))
    index = int(np.argmax(pool))
    delta = float(pool[index] - median)
    support.update(peak_minus_background_db=delta, background_mad_db=float(mad),
                   standardized_peak=delta / max(1., float(1.4826 * mad)))
    return support, offsets[inner & valid][index]


def read_image(product, no_cache, points, offsets, inner, ring, masks):
    token = product.split("_")[4]
    year, month, day = token[:4], int(token[4:6]), int(token[6:8])
    base = f"https://{HOST}/GRD/{year}/{month}/{day}/IW/DV/{product}"
    receipt = {"product": product, "measurement_url": base + "/measurement/iw-vh.tiff",
               "annotation_url": base + "/annotation/iw-vh.xml"}
    try:
        reader = FastGRD(product, receipt["measurement_url"], receipt["annotation_url"], 31,
                         no_cache, fetch=True, max_network_bytes=IMAGE_BYTE_CAP)
        values = reader.points(points)
    except (FileNotFoundError, ValueError, OSError) as error:
        receipt.update(status="image_unavailable", failure=str(error))
        return receipt, None
    receipt.update(reader.receipt)
    sites = [measure_site(power, offsets, inner, ring, water)
             for power, water in zip(values, masks, strict=True)]
    target, peak_offset = sites[0]
    controls = [site[0]["standardized_peak"] for site in sites[1:]
                if "standardized_peak" in site[0]]
    receipt.update(status="measured", target=target, eligible_controls=len(controls),
                   controls_standardized_peaks=controls)
    passing = (peak_offset is not None and len(controls) >= 5
               and target["standardized_peak"] >= MINIMUM_SCORE
               and target["standardized_peak"] > max(controls))
    receipt["passes_fixed_contrast"] = bool(passing)
    if peak_offset is not None:
        receipt["peak_distance_to_chart_location_m"] = float(np.linalg.norm(peak_offset))
    return receipt, peak_offset if passing else None


def run(ocean, longitude, latitude, no_cache):
    if no_cache.exists():
        raise ValueError("Use a nonexistent path so that imagery is read only from its public source")
    origin = utm_31n(longitude, latitude)
    directions = np.arange(8) * np.pi / 4
    centers = np.vstack((origin, origin + CONTROL_DISTANCE_M
                         * np.column_stack((np.cos(directions), np.sin(directions)))))
    side = np.arange(-220, 221, GRID_M)
    east, north = np.meshgrid(side, side)
    offsets = np.column_stack((east.ravel(), north.ravel()))
    distance2 = np.square(offsets).sum(axis=1)
    inner = distance2 <= 60**2
    ring = (distance2 >= 100**2) & (distance2 <= 220**2)
    points = centers[:, None] + offsets[None]
    latlon = inverse_utm(points.reshape(-1, 2), 31).reshape(points.shape)
    masks = contains_xy(local_water(ocean, longitude, latitude), latlon[..., 1], latlon[..., 0])
    print(f"Prepared {len(centers)} sea-masked windows for {len(PRODUCTS)} products", flush=True)
    products = []
    with ThreadPoolExecutor(5) as executor:
        jobs = [executor.submit(read_image, product, no_cache, points, offsets, inner, ring, masks)
                for product in PRODUCTS]
        for job in jobs:
            row, location = job.result()
            products.append((row, location))
            print(json.dumps(row, allow_nan=False), flush=True)
    passing = [(row["product"], point) for row, point in products if point is not None]
    drift = [{"products": [a, b], "separation_m": float(np.linalg.norm(x - y))}
             for (a, x), (b, y) in combinations(passing, 2)]
    return {
        "products": [row for row, _ in products],
        "maximum_network_body_bytes_per_image": IMAGE_BYTE_CAP,
        "coordinate_sampling_m": GRID_M,
        "search_radius_m": 60,
        "background_ring_m": [100, 220],
        "control_distance_m": CONTROL_DISTANCE_M,
        "minimum_standardized_peak": MINIMUM_SCORE,
        "pairwise_passing_peak_separation_m": drift,
        "passes_repeated_position_rule": len(passing) >= 3
        and all(pair["separation_m"] <= MAX_REPEAT_DRIFT_M for pair in drift),
        "chart_and_peak_coordinates_persisted": False,
        "alarm_association_performed": False,
        "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("--chart-lon-lat", required=True, type=float, nargs=2)
    cli.add_argument("--no-cache", type=Path, required=True)
    cli.add_argument("--report", required=True, type=Path)
    args = cli.parse_args()
    report = run(args.ocean, *args.chart_lon_lat, args.no_cache)
    with args.report.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
