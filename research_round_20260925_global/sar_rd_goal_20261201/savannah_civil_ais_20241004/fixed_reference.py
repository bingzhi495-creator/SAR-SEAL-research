"""Resolve 11 historically documented fixed Savannah civil aids in memory."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

from shapely.geometry import Point
from shapely.ops import transform
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NOAA = "https://gis.charttools.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer/1"
HISTORICAL = (
    "https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2024.pdf#page=100",
    "https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2025.pdf#page=36",
)
ROLES = {
    "civil_turning_basin_fixed_lights": (3, "kings island turning basin",
                                        frozenset(("20231017", "20060926")), "light"),
    "civil_channel_fixed_lights": (6, "port wentworth channel",
                                    frozenset(("19950228", "20130212", "20150310", "20070206")), "light"),
    "civil_channel_fixed_daybeacons": (2, "port wentworth channel",
                                        frozenset(("20201020", "20070918")), "daybeacon"),
}


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_eligible():
    """Return momentarily held positions, followed by anonymous metadata."""
    from pyproj import Geod, Transformer
    scene_mod = load_module("savannah_scene_for_aids", HERE / "ais_reference.py")
    enc_read = load_module("enc_reference_query", PUBLIC / "charleston_civil_fixed_aids/reference.py").query
    with requests.Session() as session:
        session.trust_env = False
        session.auth = lambda request: request
        receipt, footprint, area, n_stac = scene_mod.scene(session)
    row, size = enc_read(f"{NOAA}/query",
                         dict(f="json", where="1=1", geometry=",".join(map(str, footprint.bounds)),
                              geometryType="esriGeometryEnvelope", inSR="4326", outSR="4326",
                              spatialRel="esriSpatialRelIntersects", returnGeometry="true", outFields="*"))
    eligible = {label: [] for label in ROLES}
    source_dates = set()
    for feature in row["features"]:
        a = feature["attributes"]
        name = str(a.get("OBJNAM") or "").casefold()
        date = str(a.get("SORDAT") or "")
        authority = str(a.get("SORIND") or "").casefold()
        if not date or date >= "20241004" or "lnm" not in authority:
            continue
        if any(word in name for word in ("navy", "naval", "military", "coast guard", "ammunition", "buoy")):
            continue
        p = Point(feature["geometry"]["x"], feature["geometry"]["y"])
        if not footprint.covers(p):
            continue
        for role, (_, name_prefix, dates, structural_role) in ROLES.items():
            if name.startswith(name_prefix) and date in dates and structural_role in name:
                eligible[role].append((p.x, p.y))
                source_dates.add(date)
    by_structure = {k: len(points) for k, points in eligible.items()}
    if by_structure != {k: values[0] for k, values in ROLES.items()}:
        raise ValueError("The current NOAA entry set differs from the historical document admission")
    points = [p for group in eligible.values() for p in sorted(group)]
    if len(points) != len(set(points)):
        raise ValueError("Coincident points must be deduplicated")
    proj = Transformer.from_crs(4326, 32617, always_xy=True).transform
    boundary = transform(proj, footprint.boundary)
    g = Geod(ellps="WGS84")
    return points, dict(fixed_civil_count=len(points), per_structure_group=by_structure,
                        common_nominal_footprint_km2=area,
                        closest_interior_boundary_margin_m=min(boundary.distance(transform(proj, Point(*q))) for q in points),
                        pair_minimum_separation_m=min(g.inv(*p, *q)[2] for i,p in enumerate(points) for q in points[i+1:]),
                        chart_record_source_dates=sorted(source_dates), enc_layer=NOAA,
                        light_list_publication_bracket=HISTORICAL,
                        scene_clock_sha256=sha256(scene_mod.CLOCK.read_bytes()).hexdigest(),
                        product=receipt["product_id"], bounded_metadata_bytes=n_stac+size,
                        all_bbox_features=len(row["features"]), waveform_bytes=0, locations_saved_or_printed=False)


if __name__ == "__main__":
    sys.path.insert(0, "E:/SAR/seal/research_notes/sar_rd_goal_20261201/tools_local")
    _, summary = read_eligible()
    print(json.dumps(summary, indent=2, allow_nan=False))

