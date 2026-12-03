"""Measure anonymous water-grid support from the verified short-aperture antenna model."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import runpy
import sys

import numpy as np
import shapely
from shapely.geometry import shape

from beam_mask import (BoundedMetadata, PRIMARY_DB, PUBLIC, SENSITIVITY_DB, ecef, load_beam, polyval2d)

sys.path.insert(0, str(PUBLIC / "sf_authoritative_water_pair"))
from water_pair import CASE_NAMES, WATER, mapped_water, projected
from boston_pair import get, outline, parse_xml, ranged, session


STEP_M = 20.
CORNER_OFFSETS_M = STEP_M * np.asarray(((0, 0), (-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5)))
ZONE = 10
inverse_utm = runpy.run_path(str(PUBLIC / "west_seed_consensus" / "early_reference.py"))["inverse_utm"]


def reference_outline(beam):
    scenes = json.loads((PUBLIC / "independent_open_pair_novel" / "sf_pair.json").read_text(encoding="utf-8"))
    scene = scenes["scenes"][CASE_NAMES[0]]["radar"]
    stac = get(scene["source"], 96_000)
    geo = shapely.force_2d(shape(json.loads(stac)["geometry"]))
    if not geo.is_valid:
        raise ValueError("Unexpected STAC scene geometry")
    phase = outline(beam.xml, "SceneCoordinates/ImageAreaCornerPoints")
    with session() as reader:
        header, total, etag = ranged(reader, scene["sicd"], 0, 2048)
        if not header.startswith(b"NITF02.10") or total != scene["sicd_total_bytes"]:
            raise ValueError("Official SICD identity mismatch")
        payload = ranged(reader, scene["sicd"], total - 262_144, 262_144, etag)[0]
    clip = re.search(rb"<SICD\b.*?</SICD>", payload, re.S)
    image = parse_xml(clip.group())
    if image.findtext("CollectionInfo/CoreName") != scene["core_name"] or image.findtext("Timeline/CollectStart") != scene["start_utc"]:
        raise ValueError("CPHD and SICD are not the same collection")
    common = projected(phase.intersection(outline(image, "GeoData/ImageCorners")).intersection(geo))
    verified = json.loads((PUBLIC / "sf_authoritative_water_pair" / "result.json").read_text(encoding="utf-8"))
    expected = verified["passes"][CASE_NAMES[0]]["nominal_area_km2"]
    if round(common.area / 1e6, 6) != expected:
        raise ValueError("Expected exact replay of the published common outline")
    return common, dict(stac_bytes=len(stac), bounded_sicd_metadata_bytes=len(header) + len(payload), sicd_etag=etag)


def grid_points(geometry):
    x0, y0, x1, y1 = geometry.bounds
    x = np.arange(np.floor(x0/STEP_M)*STEP_M, x1, STEP_M) + STEP_M/2
    y = np.arange(np.floor(y0/STEP_M)*STEP_M, y1, STEP_M) + STEP_M/2
    xx, yy = np.meshgrid(x, y)
    cells = np.stack((xx.ravel(), yy.ravel()), axis=1)
    samples = cells[:, None] + CORNER_OFFSETS_M
    full = np.all(shapely.covers(geometry, shapely.points(samples)), axis=1)
    latitude, longitude = np.moveaxis(inverse_utm(samples[full], ZONE), -1, 0)
    if not (-90 < latitude.min() <= latitude.max() < 90 and -180 < longitude.min() <= longitude.max() < 180):
        raise ValueError("Projected cells must round-trip to valid geodetic coordinates")
    return longitude, latitude


def verify_gain_arrays(beam):
    def check(item):
        key, (origin, step, size, offset) = item
        array_kind = key.endswith("_array")
        start, stop = (88, 113) if array_kind else (0, 3)
        src = BoundedMetadata(beam.metadata["source_url"])
        src.session.trust_env = False
        src.etag = beam.metadata["etag"]
        try:
            data = src.part(offset + start * size[1] * 8, (stop - start) * size[1] * 8)
        finally:
            src.close()
        table = np.frombuffer(data, dtype=">f4").reshape((stop-start, size[1], 2))[:, start:stop, 0].astype(float)
        ax_x, ax_y = [o + np.arange(start, stop) * s for o, s in zip(origin, step)]
        xx, yy = np.meshgrid(ax_x, ax_y, indexing="ij")
        antenna = beam.tx if key.startswith("Tx") else beam.rx
        poly = antenna.array_gain if array_kind else antenna.element_gain
        offset_db = antenna.gain_zero_db if array_kind else 0.
        error = table - offset_db - polyval2d(xx, yy, poly)
        if not np.isfinite(table).all():
            raise ValueError("Incomplete sampled antenna table")
        contoured = np.abs(table - offset_db + PRIMARY_DB / -2) <= 0.5 if array_kind else np.ones_like(table, bool)
        zero = (len(table) // 2, len(table) // 2)
        mid_error = float(table[zero] - offset_db)
        if abs(mid_error) > 1e-4:
            raise ValueError("Vendor antenna pattern values disagree at the central sample")
        return key, dict(layout_rows_cols=list(size[:2]), exact_range_bytes=len(data), compared_samples=int(table.size),
                         center_gain_minus_reference_db=mid_error, polynomial_abs_approx_error_max_db=float(abs(error).max()),
                         polynomial_approx_error_rmse_db=float(np.sqrt(np.mean(error**2))),
                         polynomial_abs_error_near_half_of_two_way_primary_max_db=float(abs(error[contoured]).max()))

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(check, beam.support_info.items()))


def reference_plane_height(beam, longitude, latitude):
    def coords(path):
        node = beam.xml.find("SceneCoordinates/" + path)
        return np.asarray([float(node.findtext(key)) for key in ("X", "Y", "Z")])

    center = coords("IARP/ECF")
    axis1 = coords("ReferenceSurface/Planar/uIAX")
    axis2 = coords("ReferenceSurface/Planar/uIAY")
    normal = np.cross(axis1, axis2)
    base = ecef(longitude, latitude)
    upward = ecef(longitude, latitude, 1.) - base
    return ((center - base) @ normal) / (upward @ normal)


def evaluate():
    with ThreadPoolExecutor(2) as pool:
        water = pool.submit(mapped_water, ("california_cusp", WATER["california_cusp"]))
        beam = load_beam()
        gain_table = pool.submit(verify_gain_arrays, beam)
        scene, image = reference_outline(beam)
        _, receipt, _, inset = water.result()
        if inset is None:
            raise ValueError("No verified coastline polygon")
        intersection = inset.intersection(scene)
        lon, lat = grid_points(intersection)
        table = gain_table.result()
    baselines = {}
    for code, height in (("wgs84_zero_hae", 0.), ("vendor_cphd_planar_surface", reference_plane_height(beam, lon, lat))):
        positions = ecef(lon, lat, height)
        gain = np.min(beam.gain_min(positions), axis=1)
        available = np.all(beam.range_mask(positions), axis=1)
        baselines[code] = dict(corners_delay_eligible=int(available.sum()),
                               counts={str(db): int((available & (gain >= db)).sum()) for db in (PRIMARY_DB, SENSITIVITY_DB)},
                               area_km2={str(db): float((available & (gain >= db)).sum() * STEP_M**2 / 1e6)
                                         for db in (PRIMARY_DB, SENSITIVITY_DB)},
                               gain_db_minimum_and_median=[float(np.min(gain)), float(np.median(gain))])
    return dict(beam=beam.metadata, image_outline=image, water_source=receipt, gain_table_check=table,
                geometry=dict(easting_epsg=32610, grid_cell_m=STEP_M, shoreline_inset_m=20,
                              exact_vector_count=len(beam.pvp["TxTime"]), all_cells_center_and_corners_in_inset=int(len(lon)),
                              water_intersection_km2=round(intersection.area / 1e6, 6),
                              whole_cell_water_km2=float(len(lon) * STEP_M**2 / 1e6), surfaces=baselines),
                pre_fixed_two_way_relative_db_primary=PRIMARY_DB, pre_fixed_two_way_relative_db_sensitivity=SENSITIVITY_DB,
                treatment="minimum normalized sum of transmit and receive gain over 64 pulses and five positions per cell",
                no_ais=True, no_targets=True, waveform_bytes=0, independent_gain_observation=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = evaluate()
    payload = json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    parser.parse_args().output.write_text(payload, encoding="utf-8")
    print(json.dumps(out), flush=True)
