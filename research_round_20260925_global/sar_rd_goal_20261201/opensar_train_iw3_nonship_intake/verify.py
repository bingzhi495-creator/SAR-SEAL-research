"""Verify the ordinary OpenSAR train receipt and recover legacy model fingerprints."""

from argparse import ArgumentParser
from itertools import combinations
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import transform, unary_union

from intake import PUBLIC, cohort, label_map, product


def spatial_check(project):
    from pyproj import Transformer

    polygons = {}
    for label in label_map(project).values():
        corners = label.find("ProcessingData/Corner_Coord")
        points = [list(map(float, corners.findtext(name).split())) for name in ("Longitude", "Latitude")]
        poly = Polygon(zip(*points))
        if not poly.is_valid or poly.is_empty:
            raise ValueError("Expected the published four-corner footprint")
        polygons.setdefault(product(label)[-4:], []).append(poly)
    projection = Transformer.from_crs(4326, 6933, always_xy=True)
    unions = {mother: unary_union([transform(projection.transform, poly) for poly in footprints])
              for mother, footprints in polygons.items()}
    held = ("7727", "ABAE")
    for check in held:
        if any(unions[check].intersects(value) for mother, value in unions.items() if mother != check):
            raise ValueError("The proposed entire-mother holdout overlaps another published train footprint")
    alternatives = {mother: round(unions["EA99"].intersection(unions[mother]).area / 1e6, 2)
                    for mother in ("18FA", "1F7A", "9D63", "F5D5")}
    if not all(area > 450 for area in alternatives.values()):
        raise ValueError("Expected the documented repeated EA99 footprints")
    return {"all_train_footprints_checked": sum(len(rows) for rows in polygons.values()),
            "recommended_reserved_mothers_disjoint_from_all_others": list(held),
            "recommended_pair_planar_equal_area_approx_km": round(unions[held[0]].distance(unions[held[1]]) / 1000, 2),
            "alternative_EA99_overlap_km2": alternatives,
            "other_training_footprint_overlap_pairs": [list(key) for key in combinations(sorted(unions), 2)
                                                       if unions[key[0]].intersects(unions[key[1]])]}


def verify(project, data):
    selected = cohort(project, data)
    measured = json.loads((Path(__file__).parent / "receipt.json").read_bytes())
    if measured != selected.report:
        raise ValueError("Measured cohort receipt differs")
    reference = runpy.run_path(str(PUBLIC / "rd_disjoint_spectral_rank/study.py"))
    nominal = [row.features(reference["feature_sets"]) for row in selected.original]
    old, _ = reference["training"](project, data)
    if len(nominal) != len(old) or any(a[:3] != b[:3] or any(not np.array_equal(a[3][mode], b[3][mode])
            for mode in reference["MODES"]) for a, b in zip(nominal, old, strict=True)):
        raise ValueError("Original feature rows do not reproduce exactly")
    lock = json.loads((PUBLIC / "rd_disjoint_spectral_rank/lock.json").read_bytes())["model"]
    hashes = {}
    for mode in reference["MODES"]:
        weights, _ = reference["fit"](nominal, mode)
        digest = sha256(weights.astype("<f8").tobytes()).hexdigest()
        if lock[mode]["model_parameters_sha256"] != digest:
            raise ValueError("Legacy trained parameter fingerprint changed")
        hashes[mode] = digest
    if not all(row.swath == "3" and row.role == 0 and row.both_centers_observed and row.signal.shape == (129, 33)
               and row.signal.dtype == np.dtype("<c8") for row in selected.added):
        raise ValueError("Additional cohort contains an unsupported window")
    identities = {(row.product, row.identity) for row in selected.original + selected.added}
    if len(identities) != len(selected.original) + len(selected.added):
        raise ValueError("Cohort rows share an upstream identity across crops or swaths")
    return {"receipt_reproduced": True, "original_feature_rows_equal": len(old), "legacy_parameter_sha256": hashes,
            "legacy_paired_centers": sum(row.both_centers_observed for row in selected.original),
            "additional_paired_centers": len(selected.added), "geometry": spatial_check(project)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.project, args.data), indent=2, sort_keys=True))
