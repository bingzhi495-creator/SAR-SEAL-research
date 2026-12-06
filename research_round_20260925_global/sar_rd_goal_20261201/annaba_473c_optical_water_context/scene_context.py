"""Estimate conservative distances to stable coastal structures in two historical optical crops."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parent
HISTORIC = ROOT.parent / "annaba_473c_historical_fixed_reference"
OPTICAL_SAMPLING_METERS = 10.
ORIGIN_XY = 390490., 4085690.
VIEW_RECTANGLE = box(0, 0, 181, 164)
BOUNDARY_BAND_METERS = 20.
DISTANCE_CHECKS_METERS = (20, 35, 50, 100, 300, 350)

# Independent approximate interpretation of the physical structure outlines
# in each date. Disconnected temporary texture is excluded from these traces.
SCENE_OUTLINES = {
    "S2A_32SLF_20200627_0_L2A": (
        [(0,0),(11,0),(12,12),(20,19),(30,20),(42,22),(45,33),(55,29),(64,25),(72,23),
         (81,31),(92,43),(97,51),(101,66),(102,80),(101,85),(98,85),(98,64),(96,55),(91,49),
         (88,52),(80,44),(69,32),(58,34),(55,39),(60,41),(42,52),(38,55),(37,61),(48,62),
         (48,67),(40,73),(33,80),(29,86),(24,86),(22,81),(18,79),(11,87),(8,93),(0,97)],
        [(0,146),(15,133),(25,126),(32,119),(43,110),(52,102),(59,94),(64,89),(68,90),
         (71,96),(76,97),(79,96),(79,100),(73,102),(63,109),(47,117),(45,125),(50,129),
         (52,124),(52,121),(54,120),(56,131),(52,137),(42,143),(28,150),(22,157),(16,164),(0,164)],
    ),
    "S2A_32SLF_20200630_1_L2A": (
        [(0,0),(11,0),(11,11),(20,19),(30,21),(42,22),(45,32),(55,28),(64,25),(72,23),
         (82,32),(94,45),(98,53),(101,67),(101,77),(101,85),(98,85),(97,66),(95,55),(91,50),
         (85,48),(77,40),(68,33),(57,35),(60,41),(45,51),(39,55),(40,62),(48,62),(49,67),
         (41,73),(33,79),(27,86),(25,89),(21,85),(16,82),(10,86),(8,92),(0,96)],
        [(0,146),(15,134),(24,127),(34,118),(44,109),(53,101),(58,93),(63,89),(67,89),
         (71,94),(74,96),(79,96),(79,100),(72,102),(63,107),(49,115),(44,119),(44,127),
         (47,132),(52,131),(52,121),(55,120),(55,132),(50,139),(39,145),(27,154),(17,164),(0,164)],
    ),
}
TRANSIENT_TEXTURE = {"S2A_32SLF_20200630_1_L2A": box(153., 106., 168., 111.)}


def build_structure_geometries():
    output = {}
    for scene, outlines in SCENE_OUTLINES.items():
        traced = [Polygon(points) for points in outlines]
        if any(not site.is_valid for site in traced):
            raise ValueError("Ambiguous crossing in optical interpretation vertices")
        output[scene] = unary_union(traced)
    return output


def score_point(location, geometries):
    point = Point(*location)
    if not VIEW_RECTANGLE.covers(point):
        return dict(optical_scope="outside_reviewed_crop", ground_class="unassessed", distances_m=None)
    d = [10. * item.distance(point) for item in geometries.values()]
    contact = [item.covers(point) for item in geometries.values()]
    if all(contact):
        category = "within_traced_fixed_structure_both_dates"
    elif min(d) <= BOUNDARY_BAND_METERS:
        category = "near_structure_boundary_or_date_disagreement"
    else:
        category = "water_geography_both_dates"
    texture = {scene: round(10. * outline.distance(point), 1) for scene, outline in TRANSIENT_TEXTURE.items()}
    return dict(optical_scope="within_reviewed_crop", ground_class=category,
                distances_m=[round(min(d), 1), round(max(d), 1)], fixed_trace_contacts=sum(contact),
                radii_touching_fixed_trace_on_both_dates_m=[radius for radius in DISTANCE_CHECKS_METERS if all(value <= radius for value in d)],
                within_20m_of_single_date_transient_texture=any(value <= 20. for value in texture.values()),
                nearest_single_date_transient_texture_m=min(texture.values(), default=None))


def standalone_points():
    prequalified = json.loads((HISTORIC / "VISUAL_REVIEW.json").read_text(encoding="utf-8"))
    return {
        "fixed_A": tuple(sum(scene["Jetee du Lion"][i] for scene in prequalified["dates"].values()) / 2 for i in range(2)),
        "fixed_B": tuple(sum(scene["Jetee Sud"][i] for scene in prequalified["dates"].values()) / 2 for i in range(2)),
        **{f"water_{ordinal+1}": (col,row) for ordinal, (row,col) in
           enumerate((r,c) for r in (64,86,108) for c in (124,145,166))},
    }


def external_points(input_path):
    if input_path is None:
        return {}
    if str(input_path) == "-":
        raw = json.load(sys.stdin)
    else:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
    if set(raw) != {"units", "points"} or raw["units"] not in {"crop_xy_10m", "epsg32632_xy_m"}:
        raise ValueError("Use named crop_xy_10m or epsg32632_xy_m points")
    if any(len(v) != 2 for v in raw["points"].values()):
        raise ValueError("Expected two coordinates per anonymous location")
    if raw["units"] == "epsg32632_xy_m":
        return {key: ((x - ORIGIN_XY[0]) / 10., (ORIGIN_XY[1] - y) / 10.)
                for key, (x, y) in raw["points"].items()}
    return raw["points"]


def receipt(input_path):
    geometries = build_structure_geometries()
    evidence = HISTORIC / "receipt.json"
    historical = json.loads(evidence.read_text(encoding="utf-8"))
    sources = {scene["item"]: dict(datetime=scene["datetime"], raster_sha256=scene["sampled_raster_sha256"],
                                   support_shape=scene["raster_shape"], read_bytes=scene["transferred"])
               for scene in historical["optical"]}
    if set(geometries) != set(sources):
        raise ValueError("Historical optical evidence differs from reviewed masks")
    controls = {key: score_point(loc, geometries) for key, loc in standalone_points().items()}
    candidate = {key: score_point(loc, geometries) for key, loc in external_points(input_path).items()}
    return dict(historical_parent_receipt_sha256=sha256(evidence.read_bytes()).hexdigest(), source_support=sources,
                historic_sensor_offsets_s=historical["optical_time_from_raw_s"],
                optical_resolution_m=OPTICAL_SAMPLING_METERS, boundary_band_m=BOUNDARY_BAND_METERS,
                references=controls, anonymized_candidates=candidate, comparison_uses_two_dates=True,
                optical_scene_bytes_persisted=0, waveform_bytes_read=0, newly_scoreable_scenes=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--anonymous-local-coordinates", type=Path)
    args = parser.parse_args()
    result = receipt(args.anonymous_local_coordinates)
    (ROOT / "receipt.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key, section in (("references", "historical controls"), ("anonymized_candidates", "anonymous candidates")):
        print(section, result[key])
