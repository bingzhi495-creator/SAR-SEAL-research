"""Reassociate retained May RD candidates with ordinary official reference data."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_native_window_transfer"))
from extract import ordinary, source_header


DAYS = ("20200511", "20200514")
RADIUS_M = 200.


def read(path):
    return json.loads(ordinary(path).read_bytes())


def libraries(data, project):
    sys.path[:0] = [str(ordinary(folder)) for folder in
                    (project / "tools_local", project, data / "phase_history_rd/deps")]


def recover_domain(project, day, chart_products):
    import shapefile
    from pyproj import Transformer
    from shapely.ops import transform, unary_union

    from make_searchable_sea import TO_DEGREES, TO_METERS, mask_from_reader
    from rc_geolocation import ChipGeometry

    folder = project / "third_development_footprint"
    if day == DAYS[1]:
        folder = folder / "additional" / day
    source = read(folder / "reference.json")
    product = source["product"]
    keys = sorted((key for key, scene in chart_products.items() if scene == product), key=int)
    if not len(keys) == source["n_chips"] or product.split("_")[5][:8] != day:
        raise ValueError("Unexpected May public product membership")

    annotations = project / "engineering_local/safe_annotations"
    pieces = []
    for key in keys:
        label = ordinary(project / "intake_local/full_labels/train" / f"DB_OPENSAR_VD_{key}.xml")
        swath = ET.parse(label).findtext("SARData/SLCSwath")
        if swath not in {"1", "2", "3"}:
            raise ValueError("Invalid published swath")
        ordinary(annotations / product / f"IW{swath}.xml")
        header = source_header(project, key, product, swath)
        padded = ChipGeometry.from_metadata(header, annotations, (1024, 512))
        geometry = ChipGeometry.from_metadata(header, annotations, (padded.expected_height(), 512))
        polygons = geometry.searchable_polygons()
        if polygons:
            pieces.append(unary_union(polygons))
    if len(pieces) != len(keys) - source["empty_searchable_chips"]:
        raise ValueError("Ordinary SAFE data differ from archived physical support")

    footprint = unary_union(pieces)
    coastline = ordinary(project / "geometry_local/ne_10m_land.zip")
    with shapefile.Reader(str(coastline)) as reader:
        water_m = transform(TO_METERS, footprint).difference(mask_from_reader(reader, footprint))
    area = water_m.area / 1.e6
    expected_area = read(folder / "water_area.json")["scenes"][product]["natural_earth_water_km2"]
    if abs(area - expected_area) >= 1.e-7:
        raise ValueError("Ordinary geometry does not reproduce original water area")

    water = transform(TO_DEGREES, water_m)
    middle = water.centroid
    zone = (32600 if middle.y >= 0 else 32700) + int((middle.x + 180) // 6) + 1
    forward = Transformer.from_crs(4326, zone, always_xy=True)
    inverse = Transformer.from_crs(zone, 4326, always_xy=True)
    xmin, _, _, ymax = transform(forward.transform, water).bounds
    origin = np.array([np.floor(xmin / 20.) * 20. - 600., np.ceil(ymax / 20.) * 20. + 600.])
    return source, water, area, zone, origin, inverse


def references(project, source, water):
    from shapely.prepared import prep
    from score_ground import reference_by_product

    product = source["product"]
    mapping = ordinary(project / "engineering_local/mapping.csv")
    with mapping.open(encoding="utf-8-sig", newline="") as stream:
        mapped = [row for row in csv.DictReader(stream) if row["SLC_product_identifier"] == product]
    if len(mapped) != 1 or mapped[0]["scene_id"] != source["xview3_scene_id"]:
        raise ValueError("The acquisition does not uniquely map to the registered public scene")
    if mapped[0]["DATA_PARTITION"].lower() != source["upstream_partition"]:
        raise ValueError("The scene does not belong to the registered public partition")
    reference = ordinary(project / "engineering_local/SLCvalidation.csv")
    events = reference_by_product(reference, {product: prep(water)})[product]
    roles = Counter(role for role, _ in events)
    if roles != source["sea"]["ne"]["roles"]:
        raise ValueError("The public water reference counts differ from the earlier receipt")
    return events, roles


def verify_windows(data, day, calls):
    path = ordinary(data / "west_early_extreme_rank" / f"{day}_patches.npz")
    with np.load(path, allow_pickle=False) as bundle:
        patches, mask = bundle["train_patches"], bundle["train_mask"]
        np.testing.assert_array_equal(bundle["train_calls"], calls)
    if patches.shape != (len(calls), 2, 5, 5) or mask.shape != (len(calls), 5, 5):
        raise ValueError("Expected paired 5 by 5 RD patches and observation masks")
    if not np.isfinite(patches).all() or not mask[:, 2, 2].all():
        raise ValueError("Some retained candidates lack an observed pair of channel centers")
    return int(mask.all(axis=(1, 2)).sum())


def audit(data: Path, project: Path):
    libraries(data, project)
    from pyproj import Geod
    from shapely import intersects_xy
    from score_ground import xyz

    chart_products = read(project / "intake_local/full_labels/train/patch_to_acquisition.json")
    geod = Geod(ellps="WGS84")
    by_date = {}
    for day in DAYS:
        source, water, area, zone, origin, inverse = recover_domain(
            project, day, chart_products["id_to_sar_product"])
        receipt = read(PUBLIC / "early_native_candidate_pool" / f"admission_{day}.json")
        archive = ordinary(data / "early_native_candidate_pool" / f"{day}_train.npz")
        with np.load(archive, allow_pickle=False) as bundle:
            calls, known = bundle["calls"], bundle["is_ship"]
        if calls.shape != (len(known), 3) or known.dtype != np.bool_ or not np.isfinite(calls).all():
            raise ValueError("Unexpected retained candidate format")
        if np.any(np.diff(calls[:, 0]) > 0) or np.any(calls[:, 0] < receipt["threshold"]):
            raise ValueError("Retained rows do not preserve the previously locked ranking and cutoff")
        np.testing.assert_array_equal(calls[:, 1:], calls[:, 1:].astype(int))
        xy = origin + 20. * (calls[:, [2, 1]] + .5) * [1., -1.]
        lon, lat = inverse.transform(*xy.T)
        if not intersects_xy(water, lon, lat).all():
            raise ValueError("Some retained candidate centers are outside the recovered water geometry")

        events, reference_roles = references(project, source, water)
        ref_xyz = np.stack([position for _, position in events])
        points = np.stack([xyz(y, x) for x, y in zip(lon, lat, strict=True)])
        near = cKDTree(ref_xyz).query_ball_point(points, RADIUS_M)
        if any(len(group) != 1 for group in near):
            raise ValueError("Some retained centers do not have exactly one public reference")
        matches = np.array([group[0] for group in near])
        if len(np.unique(matches)) != len(matches):
            raise ValueError("More than one retained candidate refers to the same upstream event")
        roles = np.array([events[i][0] for i in matches])
        if not np.isin(roles, ("ship", "nonship")).all() or not np.array_equal(roles == "ship", known):
            raise ValueError("Ordinary reference and retained known identities disagree")
        class_counts = {"ship": int(known.sum()), "explicit_nonship": int((~known).sum())}
        if class_counts != receipt["admitted_roles"]:
            raise ValueError("Reassociated labels disagree with the previous aggregate receipt")

        rx, ry, rz = ref_xyz.T
        ref_lon = np.rad2deg(np.arctan2(ry, rx))
        ref_lat = np.rad2deg(np.arctan2(rz, np.hypot(rx, ry)))
        _, _, geodesic = geod.inv(
            np.broadcast_to(lon[:, None], (len(lon), len(events))),
            np.broadcast_to(lat[:, None], (len(lat), len(events))),
            np.broadcast_to(ref_lon, (len(lon), len(events))),
            np.broadcast_to(ref_lat, (len(lat), len(events))),
        )
        admitted = geodesic <= RADIUS_M
        independent = (admitted.sum(1) == 1) & admitted[np.arange(len(calls)), matches]
        if not independent.all():
            raise ValueError("The independent ellipsoidal check changes a 200 m association")

        by_date[day] = {
            "known_ship": class_counts["ship"],
            "known_nonship": class_counts["explicit_nonship"],
            "unique_public_reference_matches": len(matches),
            "independent_wgs84_matches_agree": int(independent.sum()),
            "roles_agree": len(roles),
            "wet_reference_roles": dict(reference_roles),
            "same_rows_with_measured_dual_pol_centers": len(calls),
            "complete_5x5_patches": verify_windows(data, day, calls),
            "continuous_water_km2": area,
            "map_epsg": zone,
            "maximum_matched_distance_m": round(float(geodesic[np.arange(len(calls)), matches].max()), 2),
            "previous_score_cutoff": receipt["threshold"],
        }
    return {
        "scope": "Retained historical May training candidates only",
        "reference_radius_m": RADIUS_M,
        "weak_background_added": False,
        "full_candidate_scan_replayed": False,
        "formal_confirmation_accessed": False,
        "by_date": by_date,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.data.absolute(), args.project.absolute()), indent=2, allow_nan=False) + "\n"
    (HERE / "may_admission.json").write_text(report, encoding="utf-8")
    print(report, end="")
