"""Compare candidate proximity at ship positions with nearby same-chart control positions."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape
from shapely.prepared import prep

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "tools_local"))
from pyproj import Geod
sys.path.insert(0, str(ROOT))
from score_ground import geocode, reference_by_product, xyz

GEOD = Geod(ellps="WGS84")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lon_lat(vector):
    x, y, z = vector
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))


def paired_sites(ships, region, pieces, radius):
    known = cKDTree(ships)
    pairs = []
    for ship in ships:
        lon, lat = lon_lat(ship)
        source = Point(lon, lat)
        charts = [poly for poly in pieces.values() if poly.covers(source)]
        controls = []
        for bearing in np.arange(16) * 22.5:
            x, y, _ = GEOD.fwd(lon, lat, bearing, radius)
            point = Point(x, y)
            vector = xyz(y, x)
            if region.covers(point) and any(poly.covers(point) for poly in charts) and known.query(vector)[0] > 200:
                controls.append(vector)
        if controls:
            pairs.append((ship, np.asarray(controls)))
    return pairs


def paired_summary(positions, pairs):
    tree = cKDTree(np.asarray(positions).reshape(-1, 3))
    ship_hits = []
    control_rates = []
    for ship, control in pairs:
        ship_hits.append(tree.query(ship)[0] <= 200)
        control_rates.append(np.mean(tree.query(control)[0] <= 200))
    return dict(paired_ships=len(pairs), offset_sites=sum(len(c) for _, c in pairs),
                ships_covered=int(sum(ship_hits)), ship_coverage=float(np.mean(ship_hits)),
                mean_within_ship_offset_coverage=float(np.mean(control_rates)),
                paired_difference=float(np.mean(np.subtract(ship_hits, control_rates))))


def evaluate(date):
    fp = ROOT / "third_development_footprint/additional" / date / "private"
    stage = ROOT / "rolling_proposals/expanded" / date
    water, = read(fp / "water_ne.geojson")["features"]
    scene = water["properties"]["product"]
    region = prep(shape(water["geometry"]))
    pieces = {str(f["properties"]["id"]): prep(shape(f["geometry"]))
              for f in read(fp / "searchable.geojson")["features"]}
    truth = reference_by_product(fp / "source.csv", {scene: region})[scene]
    ships = np.array([s for role, s in truth if role == "ship"])
    pairs = {r: paired_sites(ships, region, pieces, r) for r in (750, 1250)}
    lock = read(stage.parent / "selection.json")["thresholds"]
    configurations = [("standard", "baseline", 0.0), ("coverage_cut", "zero100", lock["first80"]),
                      ("strict_cut", "baseline", lock["best_budget"])]
    if date == "20200706":
        configurations.insert(0, ("rpn", "rpn", -float("inf")))
    result = {}
    cache = {}
    for name, file, threshold in configurations:
        if file not in cache:
            args = SimpleNamespace(predictions=stage / "private" / (file + ".json"), format="projected",
                                   validation=ROOT / "third_development_signal/additional" / date / "private/native",
                                   safe=ROOT / "engineering_local/safe_annotations")
            cache[file] = geocode(args, {scene: region}, pieces, expected_charts=len(pieces))[scene]
        coords = [pos for score, pos, _ in cache[file] if score >= threshold]
        result[name] = {str(r): paired_summary(coords, rows) for r, rows in pairs.items()}
        result[name]["candidate_centres"] = len(coords)
        result[name]["all_ships_covered"] = int(np.sum(cKDTree(np.asarray(coords).reshape(-1, 3)).query(ships)[0] <= 200))
    return dict(reference_ships=len(ships), charts=len(pieces), stages=result)


if __name__ == "__main__":
    values = {date: evaluate(date) for date in ("20200706", "20200719")}
    (OUT / "coverage.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf8")
