"""Recalculate public historical Oulu chart crossings and uncertainty offline."""
from math import atan2, cos, degrees, hypot, radians
from pathlib import Path
import json

import numpy as np


HERE = Path(__file__).resolve().parent
CITY_WMS = "https://e-kartta.ouka.fi/TeklaOgcWebOpen/WMS.ashx"
PORT_CHART = "https://ouluport.com/wp-content/uploads/2018/04/jatehuoltosuunnitelma2017liitteineen.pdf#page=33"
BBOX = (25.399, 64.989, 25.438, 65.012)
SIZE = (1200, 1700)
CONTROLS = (
    ("NW tip of OR north quay", (1802, 1785), (553, 879)),
    ("inside corner at south end of OR main quay", (1769, 2058), (529, 1110)),
    ("east shoulder of south-end ramp at OR", (1788, 2046), (546, 1095)),
    ("shoreward join of the southwest end of NS main quay", (2016, 1451), (729, 604)),
    ("landward corner by the OR cross-pier", (1938, 1740), (667, 839)),
    ("southwest corner near the OR north quay ramp", (1853, 1990), (599, 1055)),
)
QUAYS = {
    "OR102": (((1694, 1968), (1758, 2054)), (500, 1070), 25, -90),
    "NS201": (((2135, 1360), (2200, 1308)), (850, 500), 35, -90),
}


def lat_lon(xy):
    xmin, ymin, xmax, ymax = BBOX
    x, y = xy
    return float(ymax - (y + 0.5) * (ymax - ymin) / SIZE[1]), float(xmin + (x + 0.5) * (xmax - xmin) / SIZE[0])


def delta_m(first, second):
    lat1, lon1 = first
    lat2, lon2 = second
    return (lat2 - lat1) * 111492.0, (lon2 - lon1) * 111560.0 * cos(radians((lat1 + lat2) / 2))


def fit(controls):
    design, response = [], []
    for _, (x, y), (u, v) in controls:
        design.extend(((x, y, 1, 0), (y, -x, 0, 1)))
        response.extend((u, v))
    a, b, dx, dy = np.linalg.lstsq(design, response, rcond=None)[0]
    return np.array(((a, -b), (b, a))), np.array((dx, dy))


def compute():
    matrix, shift = fit(CONTROLS)
    omitted = [fit(CONTROLS[:i] + CONTROLS[i+1:]) for i in range(len(CONTROLS))]
    checks = []
    for (name, source, point), (other_matrix, other_shift) in zip(CONTROLS, omitted):
        held_back_point = np.array(source) @ other_matrix + other_shift
        checks.append(dict(feature=name, pdf_px=source, ortho2020_px=point,
                           residual_m=round(hypot(*delta_m(lat_lon(point), lat_lon(np.array(source) @ matrix + shift))), 2),
                           leave_one_out_m=round(hypot(*delta_m(lat_lon(point), lat_lon(held_back_point))), 2)))
    results = {}
    for name, (segment, preliminary, pad, side) in QUAYS.items():
        source_mid = np.array(segment).mean(axis=0)
        endpoints = np.array(segment) @ matrix + shift
        midpoint = lat_lon(endpoints.mean(axis=0))
        start, end = map(lat_lon, endpoints)
        north, east = delta_m(start, end)
        line_bearing = degrees(atan2(east, north)) % 360
        omitted_moves = [hypot(*delta_m(midpoint, lat_lon(source_mid @ m + s))) for m, s in omitted]
        results[name] = dict(pdf_quay_segment_px=segment, endpoint_lat_lon=[start, end], representative_lat_lon=midpoint,
                             along_quay_deg=round(line_bearing, 2), water_normal_deg=round((line_bearing + side) % 360, 2),
                             line_length_m=round(hypot(north, east), 2), practical_reference_buffer_m=pad,
                             leave_one_out_midpoint_max_m=round(max(omitted_moves), 2),
                             previous_anchor_lat_lon=lat_lon(preliminary),
                             previous_to_refined_m=round(hypot(*delta_m(lat_lon(preliminary), midpoint)), 2))
    return dict(chart=PORT_CHART, chart_native_label_year=2015, chart_pdf_publication_year=2017,
                chart_render_scale=1.4, chart_render_size_px=[2358, 3338], ortho_bbox_lon_lat=BBOX,
                ortho_size_px=SIZE, ortho_wms=CITY_WMS, ortho_wms_version="1.1.1",
                ortho_layers={"2017":"Ilmakuva", "2020":"Ilmakuva 2020 re", "2022":"Ilmakuva 2022"},
                controls=checks, berth_references=results, measured_vessel_centers=0, new_scored_vessels=0,
                new_formal_area_km2=0)


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, allow_nan=False))
