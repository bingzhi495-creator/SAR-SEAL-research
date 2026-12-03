"""Bounded, no-AIS focused GRD access and support audit of ordinary group 10."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
import requests
from scipy.spatial import cKDTree
from shapely import intersects_xy
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_grd_polar_contrast"))
from polar_reader import PolarGRD
from halo import ground_pixels
from raster import ordinary_file

DATE = "20241026"
GROUP = 10
ZONE = 33
BANK_EPSG = 3035  # align_ais.support_registrations uses LAEA Europe for October.
GRD_SAMPLER_EPSG = 32633
RANGE_BUDGET = 12 << 20
RING_RADIUS = 160.0
CORE_NEAR = 75.0
FIELDS = ("core", "classic_low", "cnn_low", "mixed_low")
GRD = "S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D"
GRD_ITEM = ("https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/"
            + GRD.rsplit("_", 1)[0])
GRD_BASE = f"https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/{GRD}"
MEASUREMENT = GRD_BASE + "/measurement/iw-vv.tiff"
ANNOTATION = GRD_BASE + "/annotation/iw-vv.xml"
ASF = "https://api.daac.asf.alaska.edu/services/search/param"


def read_json(path):
    checked = ordinary_file(path)
    if checked is None:
        raise FileNotFoundError(path)
    return json.loads(checked.read_text(encoding="utf-8-sig"))


def archive(data):
    directory = "scandinavia_candidate_union"
    manifest = read_json(PUBLIC / directory / "blind.json")["dates"][DATE]
    source = ordinary_file(data / directory / f"blind_{DATE}.npz")
    if source is None:
        raise FileNotFoundError("Completed ordinary development bank has not been materialized")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(262144), b""):
            digest.update(block)
    if digest.hexdigest() != manifest["blind_hash"]:
        raise ValueError("Ordinary bank differs from the public prior commitment")
    selected = {}
    with np.load(source, allow_pickle=False) as arrays:
        for key in FIELDS:
            rows = arrays[key]
            if rows.shape != (manifest["counts"][key], 3) or not np.isfinite(rows).all():
                raise ValueError(f"Incorrect ordinary bank array {key}")
            selected[key] = rows[rows[:, 0] == GROUP, 1:]
    return selected


def http_json(url, params=None):
    cap = 192 << 10
    with requests.get(url, params=params, auth=lambda prepared: prepared, allow_redirects=False,
                      stream=True, timeout=(6, 16)) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("Expected an anonymous catalogue response")
        body = response.raw.read(cap + 1, decode_content=True)
    if len(body) > cap:
        raise ValueError("Public catalogue response exceeded its bound")
    return json.loads(body), len(body)


def public_geometry(route):
    item, catalogue_bytes = http_json(GRD_ITEM)
    burst, burst_bytes = http_json(ASF, dict(granule_list=route["matched_slc_catalogue_id"], output="geojson"))
    if len(burst["features"]) != 1:
        raise ValueError("No unique analogue of the predetermined SLC burst")
    focused = burst["features"][0]
    if focused["properties"]["fileID"] != route["matched_slc_catalogue_id"]:
        raise ValueError("Returned burst identifier must match the predetermined group")
    meta = item["properties"]
    times = [datetime.fromisoformat(value.replace("Z", "+00:00")) for value in (
        meta["start_datetime"], route["first_utc"], route["last_utc"], meta["end_datetime"])]
    if (meta["sat:absolute_orbit"] != 56269 or meta["sar:instrument_mode"] != "IW"
            or int(meta["s1:datatake_id"]) != int("06E3F0", 16)
            or not times[0] < times[1] < times[2] < times[3]
            or not item["assets"]["vv"]["href"].endswith(f"/{GRD}/measurement/iw-vv.tiff")):
        raise ValueError("GRD does not match the predetermined group orbit, acquisition or timing")
    return item, shape(focused["geometry"]), catalogue_bytes + burst_bytes


def transform_xy(transformer, xy):
    return np.stack(transformer.transform(xy[..., 0], xy[..., 1]), axis=-1)


def bounds_coverage(reader, geometry, selected, to_utm):
    coverage = {}
    to_geo = Transformer.from_crs(BANK_EPSG, 4326, always_xy=True)
    for name, xy in selected.items():
        lon, lat = transform_xy(to_geo, xy).T
        in_burst = intersects_xy(geometry, lon, lat)
        yx = ground_pixels(reader, transform_xy(to_utm, xy))
        in_grd = np.zeros(len(xy), bool)
        in_grd[yx[:, 0]] = True
        coverage[name] = {
            "count_group10": len(xy),
            "inside_nominal_slc_burst": int(in_burst.sum()),
            "grd_grid_interior": int(in_grd.sum()),
            "inside_both": int((in_burst & in_grd).sum()),
        }
    return coverage


def sample_alarms(reader, selected, to_utm):
    names = FIELDS[1:]
    alarms = np.unique(np.vstack([selected[k] for k in names]), axis=0)
    if not len(alarms):
        raise ValueError("Predetermined ordinary bank has no group-10 low-budget alarms")
    rad = np.arange(8) * (np.pi / 4)
    offsets = np.vstack((np.zeros(2), RING_RADIUS * np.column_stack((np.cos(rad), np.sin(rad)))))
    locations = alarms[:, None, :] + offsets
    distance_to_rd = cKDTree(selected["core"]).query(locations)[0]
    _, _, dn = reader.sample(transform_xy(to_utm, locations))
    usable = np.isfinite(dn) & (distance_to_rd <= CORE_NEAR)
    valid_ring = usable[:, 1:].sum(axis=1)
    paired = usable[:, 0] & (valid_ring >= 5)
    contrast = np.full(len(dn), np.nan)
    contrast[paired] = dn[paired, 0] - np.nanmedian(np.where(usable[paired, 1:], dn[paired, 1:], np.nan), axis=1)
    lookup = {tuple(xy): i for i, xy in enumerate(alarms)}
    groups = {k: np.array([lookup[tuple(xy)] for xy in selected[k]], dtype=int) for k in names}
    groups["unique_union"] = np.arange(len(alarms))
    report = {}
    for k, ids in groups.items():
        v = contrast[ids]
        included = np.isfinite(v)
        report[k] = {
            "alarm_count": int(len(ids)),
            "center_finite_and_near_rd_core": int(usable[ids, 0].sum()),
            "center_and_at_least_5_finite_common_ring_points": int(included.sum()),
            "median_center_minus_ring_dn_power_db": float(np.median(v[included])) if included.any() else None,
        }
    return report


def measure(data):
    route = read_json(PUBLIC / "denmark_public_burst_geometry" / "october_narrow_route.json")
    if route["group"] != GROUP or route["polarization"] != "VV" or route["swath"] != "IW3":
        raise ValueError("Predetermined public group has changed")
    selected = archive(data)
    item, geometry, metadata_bytes = public_geometry(route)
    # This intentionally absent directory keeps the shared reader in network-only RAM mode.
    absent_cache = HERE / "nonexistent_cog_cache"
    if absent_cache.exists() or absent_cache.is_symlink():
        raise ValueError("Unexpected existing cache path")
    reader = PolarGRD(GRD, MEASUREMENT, ANNOTATION, ZONE, absent_cache,
                      polarization="VV", fetch=True, max_network_bytes=RANGE_BUDGET)
    to_utm = Transformer.from_crs(BANK_EPSG, GRD_SAMPLER_EPSG, always_xy=True)
    coverage = bounds_coverage(reader, geometry, selected, to_utm)
    alarms = sample_alarms(reader, selected, to_utm)
    return {
        "date": DATE, "group": GROUP, "subswath": "IW3", "polarization": "VV",
        "ordinary_bank_epsg": BANK_EPSG, "grd_sampler_epsg": GRD_SAMPLER_EPSG,
        "scope": "ordinary_full_group_RD_low_budget_alarms_and_core",
        "raw_product": route["raw_product"], "raw_group_first_utc": route["first_utc"],
        "raw_group_last_utc": route["last_utc"], "grd": GRD, "grd_stac": GRD_ITEM,
        "grd_first_utc": item["properties"]["start_datetime"], "grd_last_utc": item["properties"]["end_datetime"],
        "grd_vv_measurement": MEASUREMENT, "grd_vv_annotation": ANNOTATION,
        "slc_burst": route["matched_slc_catalogue_id"], "catalogue_bytes": metadata_bytes,
        "grd_network_budget_bytes": RANGE_BUDGET, "grd_receipt": reader.receipt,
        "group_geometry": coverage, "sampled_alarms": alarms, "ring_radius_m": RING_RADIUS,
        "ring_points": 8, "core_proximity_required_m": CORE_NEAR,
        "whole_grd_image_written": False, "ais_data_read": False, "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "comparison.json")
    args = parser.parse_args()
    receipt = measure(args.data_root.resolve())
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
