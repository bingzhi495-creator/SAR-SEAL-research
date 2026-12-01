"""Lock one unshared chip and its same-acquisition background for each event."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Geod
from scipy.spatial import cKDTree
import shapefile
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union
from shapely.prepared import prep

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from rc_geolocation import ChipGeometry

SALT = "inverse-event-20261201-v1"
GEOD = Geod(ellps="WGS84")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


def xyz(lon, lat):
    lon, lat = np.broadcast_arrays(*np.deg2rad((lon, lat)))
    return np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)),
        axis=-1)


def distance(a, b):
    return GEOD.inv(a[0], a[1], b[0], b[1])[2]


class References:

    def __init__(self, rows):
        self.xy = {}
        self.by_id_swath = defaultdict(list)
        for r in rows:
            event = r["detect_id"]
            point = float(r["detect_lon"]), float(r["detect_lat"])
            if event in self.xy:
                assert distance(point, self.xy[event]) < 1
            self.xy[event] = point
            self.by_id_swath[event, r["swath_index"]].append(r)
        self.events = list(self.xy)
        lon, lat = np.array(list(self.xy.values())).T
        self.tree = cKDTree(xyz(lon, lat))

    def nearby(self, point, radius, exclude=None):
        indices = self.tree.query_ball_point(xyz(*point), radius / 6_300_000)
        return any(self.events[i] != exclude
                   and distance(point, self.xy[self.events[i]]) < radius
                   for i in indices)


def land_mask(refs):
    bounds = []
    for ref in refs.values():
        lon, lat = np.array(list(ref.xy.values())).T
        bounds.append(
            box(lon.min() - .3,
                lat.min() - .3,
                lon.max() + .3,
                lat.max() + .3))
    study_area = unary_union(bounds)
    pieces = []
    with shapefile.Reader(str(ROOT /
                              "geometry_local/ne_10m_land.zip")) as reader:
        for record in reader.iterShapes(bbox=study_area.bounds):
            geom = shape(record.__geo_interface__)
            if not geom.is_valid:
                geom = geom.buffer(0)
            if geom.intersects(study_area):
                pieces.append(geom.intersection(study_area))
    return prep(unary_union(pieces)), prep(study_area)


def cell(row, col, geometry):
    if not (48 <= row <= 463 and 48 <= col <= 463):
        return None
    centers = np.arange(0, geometry.rc_height, 16)
    frame = int(abs(centers - geometry.pulse(row)).argmin())
    t = centers[frame]
    left = int(np.floor(col)) - 7
    if t - 32 < 0 or t + 31 >= geometry.rc_height or not geometry.valid(
            t, [left, left + 15]).all():
        return None
    return [frame, left]


def main():
    pilot = read(OUT.parent / "selection.json")["products"]
    products = sorted(pilot, key=lambda s: s.split("_")[5])
    pilot_chips = {k for entry in pilot.values() for k in entry["ids"]}
    roster = read(ROOT / "rolling_origin/private/train_records.json")
    assert len(roster) == 328 and {r["scene"] for r in roster} == set(products)
    excluded = {(r["scene"], o["event"])
                for r in roster if r["id"] in pilot_chips
                for o in r["objects"]}
    sizes = {
        str(r["patch"]): r["native_shape"]
        for r in read(
            ROOT / "chart_detection/charts_private/train/index_private.json")
    }
    source = defaultdict(list)
    with (ROOT / "engineering_local/SLCvalidation.csv").open(
            encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["SLC_product_identifier"] in products:
                source[row["SLC_product_identifier"]].append(row)
    refs = {s: References(source[s]) for s in products}
    land, study_area = land_mask(refs)
    candidates = defaultdict(list)
    diagnostics = defaultdict(Counter)
    geometry_by_chip = {}
    for record in roster:
        k, s = record["id"], record["scene"]
        if k in pilot_chips:
            continue
        xml = ET.parse(
            ROOT /
            f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
        swath = xml.findtext("SARData/SLCSwath")
        assert xml.findtext("SARData/SARProduct") == s
        geometry = ChipGeometry.from_metadata(
            xml, ROOT / "engineering_local/safe_annotations", sizes[k])
        geometry_by_chip[k] = geometry
        ships = xml.findall(".//List_of_ships/Ship")
        assert len(ships) == len(record["objects"])
        for node, obj in zip(ships, record["objects"]):
            event = obj["event"]
            if (s, event) in excluded:
                continue
            rows = refs[s].by_id_swath[event, swath]
            assert rows
            states = {(r["confidence"], r["is_vessel"].lower()) for r in rows}
            if states not in ({("HIGH", "true")}, {("HIGH", "false")}):
                continue
            role = "ship" if ("HIGH", "true") in states else "nonship"
            assert obj["role"] == role and obj["confidence"] == "HIGH"
            counts = diagnostics[s, role]
            counts["eligible_confidence"] += 1
            center = node.find("Centroid_Position")
            y = float(center.findtext("Scene_Line")) - 1
            x = float(center.findtext("Scene_Sample")) - 1
            source_xy = refs[s].xy[event]
            xml_xy = float(center.findtext("Longitude")), float(
                center.findtext("Latitude"))
            assert distance(source_xy, xml_xy) < 1
            loc = cell(y, x, geometry)
            if loc is None:
                counts["edge_or_invalid"] += 1
                continue
            lat, lon = geometry.safe_geo(y, x)
            if distance(source_xy, (lon, lat)) > 200:
                counts["source_registration"] += 1
                continue
            if refs[s].nearby(source_xy, 200, exclude=event):
                counts["other_reference_200m"] += 1
                continue
            key = hashlib.sha256(
                f"{SALT}|{s}|{role}|{event}|{k}".encode()).hexdigest()
            candidates[s, role].append((key,
                                        dict(scene=s,
                                             chip=k,
                                             swath=swath,
                                             event=event,
                                             role=role,
                                             y=y,
                                             x=x,
                                             source_xy=source_xy,
                                             height=sizes[k][0],
                                             cell=loc)))
    chosen, used = [], set()
    for s in products:
        for role in ("nonship", "ship"):
            candidates[s, role].sort(key=lambda item: item[0])
        for _ in range(3):
            for role in ("nonship", "ship"):
                queue = candidates[s, role]
                while queue:
                    _, event = queue.pop(0)
                    k = event["chip"]
                    if k in used or any(
                            distance(previous["source_xy"], event["source_xy"])
                            < 300 for previous in chosen):
                        diagnostics[
                            s,
                            role]["selected_chip_or_near_selected_event"] += 1
                        continue
                    geometry = geometry_by_chip[k]
                    controls = []
                    for dy in (0, -128, 128):
                        for dx in (-224, -160, -96, 96, 160, 224):
                            y, x = event["y"] + dy, event["x"] + dx
                            loc = cell(y, x, geometry)
                            if loc is None:
                                continue
                            lat, lon = geometry.safe_geo(y, x)
                            p = Point(lon, lat)
                            if study_area.covers(p) and not land.covers(
                                    p) and not refs[s].nearby((lon, lat), 500):
                                controls.append(loc)
                    if len(controls) < 2:
                        diagnostics[s, role]["fewer_than_two_backgrounds"] += 1
                        continue
                    assert len(set(map(tuple, controls))) == len(controls)
                    event["background"] = controls
                    chosen.append(event)
                    used.add(k)
                    diagnostics[s, role]["selected"] += 1
                    break
    assert len({r["event"] for r in chosen}) == len(chosen) == len(used)
    assert not (used & pilot_chips)
    by_product = {
        s: {
            r: dict(diagnostics[s, r])
            for r in ("ship", "nonship")
        }
        for s in products
    }
    best = min(
        distance(a["source_xy"], b["source_xy"]) for n, a in enumerate(chosen)
        for b in chosen[:n])

    def footprint(k):
        xml = ET.parse(ROOT / f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml")
        corner = xml.find(".//ProcessingData/Corner_Coord")
        lat = np.fromstring(corner.findtext("Latitude"), sep=" ")
        lon = np.fromstring(corner.findtext("Longitude"), sep=" ")
        return Polygon(zip(lon,lat))

    polygons = {k:footprint(k) for k in used | pilot_chips}
    same_flight_pairs = [(a["chip"],b["chip"]) for n,a in enumerate(chosen) for b in chosen[:n]
                         if a["scene"]==b["scene"]]
    previous_pairs = [(a["chip"],k) for a in chosen for k in pilot[a["scene"]]["ids"]]

    def interior_overlaps(pairs):
        return sum(polygons[a].intersection(polygons[b]).area > 1e-12 for a,b in pairs)

    summary = dict(selected_before_reading_signal=True,
                   products=5,
                   charts=len(chosen),
                   unique_source_events=len(chosen),
                   minimum_selected_separation_m=best,
                   prior_charts_excluded=len(pilot_chips),
                   distinct_prior_events_excluded=len(excluded),
                   by_product=by_product,
                   selected_by_swath=dict(Counter(r["swath"] for r in chosen)),
                   background_windows=sum(len(r["background"]) for r in chosen),
                   same_flight_selected_footprint_pairs=len(same_flight_pairs),
                   same_flight_selected_positive_area_intersections=interior_overlaps(same_flight_pairs),
                   prior_same_flight_footprint_pairs=len(previous_pairs),
                   prior_same_flight_positive_area_intersections=interior_overlaps(previous_pairs),
                   background_count_range=[
                       min(len(r["background"]) for r in chosen),
                       max(len(r["background"]) for r in chosen)
                   ])
    write(OUT / "private/selection.json", chosen)
    write(OUT / "selection_counts.json", summary)
    print([(s.split("_")[5][:8], by_product[s]["ship"].get(
        "selected", 0), by_product[s]["nonship"].get("selected", 0))
           for s in products],
          flush=True)


if __name__ == "__main__":
    main()
