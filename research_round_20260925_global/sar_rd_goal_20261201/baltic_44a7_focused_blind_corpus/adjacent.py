"""Check whether immediate public same-datatake neighbours extend the 103D geometry."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
import requests

import study

HERE = Path(__file__).resolve().parent
SLICES = {
    "E717": ("S1A_IW_GRDH_1SDV_20241026T050816_20241026T050841_056269_06E3F0_E717",),
    "103D": (study.PRODUCT,),
    "76C4": ("S1A_IW_GRDH_1SDV_20241026T050906_20241026T050931_056269_06E3F0_76C4",),
}
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def catalog():
    query = {"$filter": " or ".join(f"Name eq '{value[0]}.SAFE'" for value in SLICES.values()),
             "$top": 10, "$select": "Name,ContentDate"}
    with requests.get(CDSE, params=query, timeout=(7, 12), auth=lambda r: r, stream=True) as response:
        response.raise_for_status()
        raw = response.raw.read(12_001)
    if len(raw) > 12_000:
        raise ValueError("Adjacent CDSE response exceeds inspection cap")
    records = {row["Name"][:-5]: row["ContentDate"] for row in json.loads(raw)["value"]}
    if set(records) != {product[0] for product in SLICES.values()}:
        raise ValueError("CDSE did not return the three fixed same-datatake slices")
    return records, dict(bytes=len(raw), sha256=study.digest(raw))


def product_geometry(product):
    previous = study.GRD
    study.GRD = study.BASE + product + "/"
    try:
        raw, receipt = study.read("manifest.safe", 32_768)
        manifest = study.xml(raw)
        level0 = [item.get("name").rsplit("/", 1)[-1] for item in manifest.findall(".//resource")
                  if item.get("role") == "Level-0 Product"]
        if len(level0) != 1 or not re.fullmatch(r"S1A_IW_RAW__0SDV_.*_056269_06E3F0_.*\.SAFE", level0[0]):
            raise ValueError("Production manifest does not match original Sentinel-1 datatake")
        with ThreadPoolExecutor(max_workers=2) as pool:
            loc = dict(zip(study.POLS, pool.map(study.Geolocation, study.POLS), strict=True))
    finally:
        study.GRD = previous
    return loc, level0[0], receipt


def authalic_check(geometry):
    a = 6378137.0
    e2 = 0.0066943799901413165
    e = e2 ** .5
    k = np.sqrt(3) / 2 / np.sqrt(1 - e2 / 4)
    first = geometry["lattice_tiles"][0]
    last = geometry["lattice_tiles"][-1]
    x = np.asarray([first["grid_x"], last["grid_x"]]) * 4000 + 125
    y = np.asarray([first["grid_y"], last["grid_y"]]) * 4000 + 125
    lon, lat = map(np.deg2rad, study.TO_LONLAT.transform(x, y))
    s = np.sin(lat)
    q = (1 - e2) * (s / (1 - e2 * s**2) - np.log((1-e*s) / (1+e*s)) / (2 * e))
    delta = np.hypot(a*k*lon - x, a*q/(2*k) - y)
    return float(np.max(delta))


def cohort_mask(tile, group_masks, n, scale):
    present = {}
    for g in ("1", "4"):
        now = np.zeros((n, n), bool)
        for x, y in group_masks[tile["key"]][g]:
            now[n - y - 1, x] = True
        present[g] = now
    masks = (present["1"] & ~present["4"], present["4"] & ~present["1"], present["1"] & present["4"])
    return np.stack(masks).repeat(scale, axis=1).repeat(scale, axis=2)


def inspect(tiles, groups, loc):
    denominator = np.zeros(3, np.int64)
    joint = np.zeros(3, np.int64)
    initial = np.zeros(3, np.int64)
    delta_clip = []
    per_tile = []
    for tile in tiles:
        point, wet = study.ground_points(groups[0], tile)
        flags = cohort_mask(tile, groups[1], groups[0]["cells_per_lattice_side"],
                            groups[0]["pixels_per_cell_side"])[:, wet]
        denominator += flags.sum(axis=1)
        eligible = {}
        approx = {}
        for pol in study.POLS:
            initial_rc = loc[pol].to_image(point)
            final_rc = loc[pol].points(point)
            shape = loc[pol].dimensions
            approv = np.isfinite(initial_rc).all(axis=1)
            confirmed = np.isfinite(final_rc).all(axis=1)
            within = np.all((final_rc >= -.5) & (final_rc < np.asarray(shape) - .5), axis=1)
            eligible[pol] = confirmed & within
            approx[pol] = approv
            if eligible[pol].any():
                now = np.linalg.norm(initial_rc[eligible[pol]] - final_rc[eligible[pol]], axis=1)
                delta_clip.append(float(now.max()))
        active = eligible["vv"] & eligible["vh"]
        initial += flags[:, approx["vv"] & approx["vh"]].sum(axis=1)
        joint += flags[:, active].sum(axis=1)
        per_tile.append(active)
    step_km2 = (groups[0]["cell_size_m"] / groups[0]["pixels_per_cell_side"])**2 / 1e6
    return dict(cohort_keys=["group1_only", "group4_only", "both"],
                requested_pixels=denominator.tolist(), passed_linear_lonlat_hull=initial.tolist(),
                valid_annotation_pixels=joint.tolist(), valid_annotation_area_km2=(joint * step_km2).tolist(),
                max_lonlat_interpolator_adjustment_in_native_pixels=max(delta_clip, default=0)), per_tile


def run(geometry_path, group_path):
    geometry, masks = [json.loads(path.read_bytes()) for path in (geometry_path, group_path)]
    require_projection = authalic_check(geometry)
    if require_projection > .1:
        raise ValueError("Grid projection and historical support convention differ")
    dates, cdse_proof = catalog()
    result, marked = {}, {}
    for suffix, (product,) in SLICES.items():
        print("Checking", suffix, "annotation area", flush=True)
        loc, native, manifest = product_geometry(product)
        scope, eligibility = inspect(geometry["lattice_tiles"], (geometry, masks), loc)
        result[suffix] = dict(scope, acquisition=dates[product], source_product=product,
                              native_parent=native, manifest_proof=manifest,
                              annotation_proof={pol: loc[pol].proof for pol in study.POLS})
        marked[suffix] = eligibility
        print(suffix, scope["valid_annotation_area_km2"], flush=True)
    total = sum(int(np.count_nonzero(before | main | after))
                for before, main, after in zip(*(marked[p] for p in SLICES), strict=True))
    complete = sum(int(np.count_nonzero(main)) for main in marked["103D"])
    coverage = json.loads((HERE / "coverage.json").read_bytes())
    step_km2 = (geometry["cell_size_m"] / geometry["pixels_per_cell_side"])**2 / 1e6
    study.save(HERE / "adjacent_annotation.json", dict(
        protocol_sha256=study.digest((HERE/"ADJACENT_PROTOCOL_ZH.md").read_bytes()),
        baseline_coverage_sha256=study.digest((HERE/"coverage.json").read_bytes()),
        cdse=cdse_proof, maximum_projection_roundtrip_m=require_projection,
        original_requested_pixels=coverage["requested_water_pixels"],
        main_annotation_valid_pixels=complete,
        main_real_vv_vh_valid_pixels=coverage["joint_valid_water_pixels"],
        main_annotation_only_minus_joint_measurement_pixels=complete-coverage["joint_valid_water_pixels"],
        union_annotation_pixels=total, incremental_annotation_area_km2=(total-complete)*step_km2,
        by_slice=result, formal_confirmation_scored=False, neighbouring_intensity_read_bytes=0,
        ais_read=False, rd_alarms_read=False, raw_echo_read=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("local_geometry", type=Path)
    parser.add_argument("local_group_masks", type=Path)
    options = parser.parse_args()
    run(options.local_geometry, options.local_group_masks)
