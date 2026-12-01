"""Partition the original search region by coverage from nonzero RD and nonzero SLC charts."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Point, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT/"tools_local"))
from pyproj import Transformer
sys.path.insert(0, str(ROOT))
from score_ground import reference_by_product
from coast_reference_audit.sites import latlon


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def measure(date):
    fp = ROOT/"third_development_footprint/additional"/date/"private"
    features = read(fp/"searchable.geojson")["features"]
    pieces = {str(f["properties"]["id"]):shape(f["geometry"]) for f in features}
    source = {"rd":ROOT/"third_development_signal/additional"/date/"private/images",
              "slc":ROOT/"focused_ceiling/private"/date/"slc"}
    live = {}
    aggregate = {}
    for domain, layer in source.items():
        ids = {f.stem for f in layer.glob("*.npy")}
        if ids != set(pieces):
            raise ValueError("Incomplete chart population")
        valid = set()
        for k in sorted(pieces):
            amplitude = np.load(layer/(k+".npy"), allow_pickle=False, mmap_mode="r")
            if amplitude.shape != (512,512) or not np.isfinite(amplitude).all() or float(amplitude.min()) < 0:
                raise ValueError("Invalid amplitudes")
            if amplitude.any():
                valid.add(k)
        live[domain] = valid
        aggregate[domain] = unary_union([pieces[k] for k in sorted(valid)])
    tag = lambda rd,slc: { (True,True):"both", (True,False):"rd_only", (False,True):"slc_only", (False,False):"neither"}[(rd,slc)]
    charts = {k:0 for k in ("both","rd_only","slc_only","neither")}
    for k in pieces:
        charts[tag(k in live["rd"], k in live["slc"])] += 1
    project = Transformer.from_crs(4326,6933,always_xy=True).transform
    regions = {}
    for mask in ("ne","gshhg"):
        water, = read(fp/("water_"+mask+".geojson"))["features"]
        region = shape(water["geometry"])
        areas = {dom:region.intersection(poly) for dom,poly in aggregate.items()}
        parts = {"both":areas["rd"].intersection(areas["slc"]), "rd_only":areas["rd"].difference(areas["slc"]),
                 "slc_only":areas["slc"].difference(areas["rd"]), "neither":region.difference(areas["rd"].union(areas["slc"]))}
        rows = {key:dict(km2=float(transform(project,poly).area/1e6), ship=0, nonship=0, uncertain=0) for key,poly in parts.items()}
        scene = water["properties"]["product"]
        ref = reference_by_product(fp/"source.csv",{scene:prep(region)})[scene]
        for role, loc in ref:
            point = Point(*latlon(loc))
            rows[tag(areas["rd"].covers(point), areas["slc"].covers(point))][role] += 1
        total = float(transform(project,region).area/1e6)
        if abs(sum(row["km2"] for row in rows.values()) - total) > .02 or abs(total-water["properties"]["area_km2"]) > .05:
            raise ValueError("Geometric coverage does not partition the registered area")
        regions[mask] = dict(original_km2=total, coverage=rows)
    return dict(registered_charts=len(pieces), nonzero_chart_counts=charts, by_mask=regions)


if __name__ == "__main__":
    values = {d:measure(d) for d in ("20200706","20200719")}
    (OUT/"support.json").write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
