"""Look up the upstream role without converting nullable vessel flags to false."""
import json
from pathlib import Path


def read_roles(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["events_by_product"]


def source_object(ship, product, swath, reference):
    c = ship.find("Centroid_Position")
    if c is None:
        return None
    key = f'{float(c.findtext("Latitude")):.7f},{float(c.findtext("Longitude")):.7f}'
    obj = reference.get(product, {}).get(key)
    if obj is None or str(swath) not in obj["swath_indices"]:
        return None
    return obj


def shore_bin(obj):
    value = obj.get("xView3_shoreline_distance_from_shore_km")
    if value is None or value < 0:
        return "missing"
    if value >= 9999:
        return "outside_2km_censored_above_10km"
    return "outside_2km" if value > 2 else "within_2km"
