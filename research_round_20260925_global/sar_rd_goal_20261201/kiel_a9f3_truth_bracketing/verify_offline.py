"""Compute conditional visibility erosion from previously released Kiel geometry."""

import json
from datetime import datetime
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import Polygon


ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def locate(node):
    if isinstance(node, dict):
        matched = ([node["modelled_ground_scatter_envelope_utc"]]
                   if node.get("longest_run") == 49 and node.get("modelled_ground_scatter_envelope_utc") else [])
        return matched + [entry for child in node.values() for entry in locate(child)]
    if isinstance(node, list):
        return [entry for child in node for entry in locate(child)]
    return []


def audit():
    notes = read("kiel_july14_unstitched_daylight_time/clock_review.json")
    camera = {row["sample"]: datetime.fromisoformat(row["readings"]["st-nikolai"]["printed_CEST_assumed"])
              for row in notes["manual_exposure_clock_review"]}
    a, b = camera[10712], camera[10714]
    timing = read("kiel_a9f3_mainlobe_timing/results.json")
    envelope, = {tuple(row) for row in locate(timing)}
    t0, t1 = map(datetime.fromisoformat, envelope)
    if not a < t0 < t1 < b:
        raise ValueError("The nominal exposure labels do not bracket the radar envelope")
    delta_limit = min((t0 - a).total_seconds(), (b - t1).total_seconds())
    midpoint = a + (b - a) / 2
    if t1 > midpoint:
        raise ValueError("This case uses the closer early frame throughout the radar window")
    near_gap = (t1 - a).total_seconds()
    roi = read("kiel_a9f3_optical_geometry/receipt.json")["visual_interest_geometry_DOP20_only"]
    projection = Transformer.from_crs(4326, 25832, always_xy=True)
    coordinates = [projection.transform(*pair) for pair in roi["vertices_lon_lat"]]
    water = Polygon(coordinates)
    if not water.is_valid or len(coordinates) != 6:
        raise ValueError("The deposited candidate polygon changed")
    output = []
    for speed in (5.4, 8.1, 10.):
        for delta in (0., 1., 2., 4.):
            buffer = (near_gap + delta) * speed * 1852 / 3600
            core = water.buffer(-buffer, quad_segs=32)
            output.append({
                "speed_kn": speed,
                "assumed_exposure_error_s": delta,
                "displacement_buffer_m": round(buffer, 6),
                "conditional_planar_core_m2": round(core.area, 6),
                "conditional_area_fraction": round(core.area / water.area, 8),
            })
    return {
        "formal_independent_scoreable_water_km2": 0,
        "nominal_DOP20_roi_m2": round(water.area, 6),
        "projection": "EPSG:25832",
        "only_displacement_erosion": True,
        "same_camera_bracketing_limit_s_exclusive": round(delta_limit, 6),
        "near_frame_max_nominal_gap_s": round(near_gap, 6),
        "radar_envelope": envelope,
        "rows": output,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
