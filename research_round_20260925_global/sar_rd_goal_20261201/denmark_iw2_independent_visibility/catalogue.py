"""Check bounded public imagery metadata at the registered Oresund cells."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

from pyproj import Transformer
import requests
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
from shapely.validation import make_valid


CENTER = datetime.fromisoformat("2024-04-03T05:25:05.045288+00:00")
NEAR = timedelta(minutes=3)
DAY_START = CENTER.replace(hour=0, minute=0, second=0, microsecond=0)
DAY_END = DAY_START + timedelta(days=1) - timedelta(microseconds=1)
DLR = "https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/{}/items"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CAP = 500_000


def utc(t):
    return t.isoformat().replace("+00:00", "Z")


def clipped_response(url, params=None, cap=CAP):
    with requests.Session() as session:
        session.auth = lambda req: req
        with session.get(url, params=params, headers={"Accept-Encoding": "identity"},
                    timeout=(7, 15), stream=True) as response:
            body = response.raw.read(cap + 1, decode_content=True)
            if len(body) > cap:
                raise ValueError("Metadata delivery exceeded fixed cap")
            return body, {"status": response.status_code, "bytes": len(body),
                          "sha256": sha256(body).hexdigest()}


def imagery_granules(instrument, area=None, *window):
    window = window or (None, None)
    start, end = window
    stac = instrument in {"ENMAP_HSI_L2A", "DESIS_HSI_L2A"}
    params = {"limit" if stac else "page_size": 8 if area is not None else 1}
    if area is not None:
        params["bbox" if stac else "bounding_box"] = ",".join(map(str, area.bounds))
    if start is not None and end is not None:
        params["datetime" if stac else "temporal"] = ("/" if stac else ",").join(map(utc, (start, end)))
    if not stac:
        params["short_name"] = instrument
    payload, receipt = clipped_response(DLR.format(instrument) if stac else CMR, params=params)
    if receipt["status"] != 200:
        return receipt
    decoded = json.loads(payload.decode("utf-8"))
    features = decoded["features"] if stac else decoded["feed"]["entry"]
    missing_geometry = 0
    overlaps = {}
    for f in features:
        if stac:
            sides = f["properties"]
            stamp = sides.get("start_datetime") or sides["datetime"]
            ident = f["id"]
            poly = make_valid(shape(f["geometry"])) if f.get("geometry") else None
        else:
            stamp = f.get("time_start")
            ident = f.get("producer_granule_id") or f["id"]
            from screen import cmr_polygons
            poly = cmr_polygons(f)
        missing_geometry += poly is None or poly.is_empty
        if (area is not None and poly is not None and not poly.is_empty
                and poly.intersection(area).area > 0 and stamp):
            t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            overlaps[ident] = (abs((t - CENTER).total_seconds()), stamp)
    closest = min(overlaps.values(), default=None)
    return receipt | {"returned_items": len(features),
                      "missing_geometry_items": missing_geometry,
                      "pagination_needed": area is not None and len(features) == params["limit" if stac else "page_size"],
                      "overlapping_items": None if area is None else len(overlaps),
                      "closest_overlapping_start_offset_seconds": None if closest is None else closest[0],
                      "closest_overlapping_start_utc": None if closest is None else closest[1]}


def whole_register_tiles(area):
    from probe import intersecting_tiles
    from tiles import tile, ring_polygon
    pieces = list(intersecting_tiles(area, 7))
    if len(pieces) > 4:
        raise ValueError("Expected local support around one group")
    rows = {}
    overlays = {}
    for z, x, y in pieces:
        receipt, layers = tile(z, x, y, CAP)
        rows[len(rows)] = receipt | {"feature_count": sum(len(features) for _, _, features in layers)}
        if not layers or receipt["truncated"]:
            continue
        for _, extent, features in layers:
            for p, kind, blob in features:
                if kind != 3 or not {"MRF", "epoch_time"} <= set(p):
                    continue
                time = datetime.fromtimestamp(p["epoch_time"], timezone.utc)
                if not DAY_START <= time <= DAY_END:
                    continue
                poly = ring_polygon(blob, z, x, y, extent)
                if poly is not None and poly.intersection(area).area > 0:
                    overlays[p["MRF"]] = abs((time-CENTER).total_seconds())
    good = all(r["status"] == 200 and not r["truncated"] for r in rows.values())
    return {"tile_count": len(rows), "tile_receipts": list(rows.values()),
            "date_overlapping_photos": len(overlays) if good else None,
            "plus_minus_three_minutes_overlapping_photos":
                sum(g <= NEAR.total_seconds() for g in overlays.values()) if good else None,
            "nearest_overlap_seconds": min(overlays.values(), default=None) if good else None}


def screen(grid, support_root):
    sys.path.insert(0, str(support_root / "iss_optical_overlap_probe"))
    sys.path.insert(1, str(support_root / "non_sar_catalogue_coastal_screen"))
    from probe import controlled
    data = json.loads(grid.read_bytes())
    xform = Transformer.from_crs(data["epsg"], 4326, always_xy=True)
    pad = data["cell_size_m"] / 2
    projected = unary_union([box(x-pad, y-pad, x+pad, y+pad)
                             for x, y in data["centers_6933"]])
    area = transform(xform.transform, projected)

    def attempt(fn, args):
        try:
            return fn(*args)
        except (ValueError, KeyError, OSError, requests.RequestException) as err:
            return {"error_type": type(err).__name__}

    names = ("ENMAP_HSI_L2A", "DESIS_HSI_L2A", "AST_L1T", "EMITL1BRAD")
    jobs = [(f"{name} global positive", imagery_granules, (name,)) for name in names]
    jobs += [(f"{name} three-minute", imagery_granules, (name, area, CENTER-NEAR, CENTER+NEAR))
             for name in names]
    jobs += [(f"{name} full UTC day", imagery_granules, (name, area, DAY_START, DAY_END)) for name in names]
    jobs += [("NASA mapped ISS", whole_register_tiles, (area,)), ("NASA mapped ISS positive", controlled, ())]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {name: pool.submit(attempt, fn, args) for name, fn, args in jobs}
        result = {name: future.result() for name, future in futures.items()}
    control = result["NASA mapped ISS positive"].copy()
    control.pop("tile", None)
    result["NASA mapped ISS positive"] = control
    return {
        "utc": utc(CENTER), "admission_half_window_seconds": NEAR.total_seconds(),
        "support_cells": len(data["centers_6933"]), "area_km2": projected.area / 1e6,
        "support_grid_sha256": sha256(grid.read_bytes()).hexdigest(),
        "catalogue": result,
        "footprints_or_image_pixels_saved": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuation", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    grid = args.continuation / "denmark_april_iw2_focused_reference" / "grid500_common_minus6.json"
    result = screen(grid, args.continuation)
    args.result.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

