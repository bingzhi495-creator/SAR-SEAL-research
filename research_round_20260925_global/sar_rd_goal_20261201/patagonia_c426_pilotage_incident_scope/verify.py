"""Recalculate C426 point exclusions from the ordinary public product cache."""
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import runpy
import sys

from shapely.geometry import Point
from shapely.ops import nearest_points


here = Path(__file__).resolve().parent
d = json.loads((here / "receipt.json").read_text(encoding="utf-8"))
module = runpy.run_path(str(here.parent / "sarfish_holdout_honduras_reference" / "probe.py"))
products = module["registry"](Path(sys.argv[1]))
polygon, = [g for key, g in products.items() if "C426" in key]
for status in d["public_named_waterway_reference_points"].values():
    point = Point(*status["lon_lat"])
    nearest = nearest_points(point, polygon)[1]
    a, b, c, e = map(radians, (point.x, point.y, nearest.x, nearest.y))
    distance = 2*6371*asin(sqrt(sin((e-b)/2)**2+cos(b)*cos(e)*sin((c-a)/2)**2))
    assert polygon.covers(point) == status["covers_point"]
    assert round(distance, 1) == status["approximate_edge_km"]
for episode in d["actual_public_incident_reads"]:
    assert episode["status"] == 200 and d["raw_utc"][0][:10] not in episode["dates"]
assert d["new_exact_synchronous_vessels"] == d["new_area_km2"] == 0
print("Verified: C426 point coverage and two incompatible incident dates.")
