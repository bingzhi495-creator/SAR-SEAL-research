"""Compare the static civilian Warnow ferry corridor with the 97AF burst footprint."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json

from PIL import Image
from pyproj import Transformer
import requests
from shapely.geometry import LineString, Polygon
from shapely.ops import transform


FERRY_WAY = "https://www.openstreetmap.org/api/0.6/way/15701714/full.json"
BURST = "https://cmr.earthdata.nasa.gov/search/concepts/G4442603137-ASF.umm_json"
ORTHO = "https://www.geodaten-mv.de/dienste/adv_dop"
ORTHO_QUERY = {"VERSION": "1.1.1", "SERVICE": "WMS", "REQUEST": "GetMap", "LAYERS": "mv_dop",
               "BBOX": "12.0902,54.174,12.1001,54.1832", "SRS": "EPSG:4326", "FORMAT": "image/jpeg",
               "WIDTH": "700", "HEIGHT": "1110", "STYLES": ""}


def read(url, limit, params=None):
    for direct in (False, True, False):
        try:
            with requests.Session() as session:
                session.trust_env = not direct
                session.auth = lambda req: req
                with session.get(url, params=params, timeout=(6, 13), stream=True) as response:
                    response.raise_for_status()
                    raw = response.raw.read(limit + 1, decode_content=True)
                    if len(raw) > limit:
                        raise ValueError("Public source exceeded bounded metadata read")
                    return raw, {"url": response.url, "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
                                 "http": response.status_code}
        except requests.RequestException:
            continue
    raise RuntimeError(f"Unable to read nominated public source {url}")


def measure():
    raw, way_source = read(FERRY_WAY, 32_768)
    entries = json.loads(raw)["elements"]
    way, = [x for x in entries if x["type"] == "way" and x["id"] == 15701714]
    assert way["tags"]["route"] == "ferry"
    nodes = {x["id"]: (x["lon"], x["lat"]) for x in entries if x["type"] == "node"}
    coords = [nodes[k] for k in way["nodes"]]
    route = LineString(coords)

    raw, asf_source = read(BURST, 65_536)
    source = json.loads(raw)
    source = source.get("umm", source)
    polygons = source["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    assert len(polygons) == 1
    burst = Polygon([(p["Longitude"], p["Latitude"]) for p in polygons[0]["Boundary"]["Points"]])

    raw, ortho_source = read(ORTHO, 800_000, ORTHO_QUERY)
    with Image.open(BytesIO(raw)) as raster:
        raster.load()
        assert raster.size == (700, 1110)
        dimensions = list(raster.size)

    utm = Transformer.from_crs(4326, 25833, always_xy=True).transform
    metric_route = transform(utm, route)
    metric_burst = transform(utm, burst)
    candidate_areas = {}
    for width in (40, 80):
        envelope = metric_route.buffer(width)
        candidate_areas[str(width)] = {"nominal_envelope_km2": envelope.area / 1e6,
                                        "in_burst_km2": envelope.intersection(metric_burst).area / 1e6}
    return {"ferry_way_source": way_source, "ferry_route_revision_date": way["timestamp"],
            "asf_source": asf_source, "georeferenced_ortho_source": ortho_source,
            "ortho_dimensions": dimensions, "terminals_lon_lat": [list(coords[0]), list(coords[-1])],
            "route_vertices": len(coords), "route_length_m": metric_route.length,
            "route_minimum_margin_to_burst_boundary_m": metric_route.distance(metric_burst.boundary),
            "route_m_in_burst": metric_route.intersection(metric_burst).length,
            "route_buffer_hypotheses": candidate_areas, "joint_temporally_audited_water_km2": 0,
            "camera_intrinsics_or_extrinsics_calibrated": False, "scored_vessel_coordinates": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(measure(), handle, indent=2, allow_nan=False)
        handle.write("\n")
