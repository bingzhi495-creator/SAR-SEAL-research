"""Check CNIG airborne capture availability at five public Valencia coastal anchors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import requests
from shapely.geometry import Point, Polygon


WMS = "https://wms-fototeca.idee.es/fototeca"
ANCHORS = {
    "Valencia_port": (-0.302, 39.448),
    "Malvarrosa": (-0.322, 39.473),
    "Sagunto": (-0.190, 39.642),
    "Cullera": (-0.216, 39.170),
    "Gandia": (-0.146, 38.997),
}
CONTROLS = {"Cadiz_port": (-6.280, 36.521), "Seville_riverfront": (-5.987, 37.378)}
FEATURE_CAP = 30
BBOX_HALF_WIDTH_DEGREES = 0.014


def get(params, byte_limit):
    with requests.get(WMS, params=params, stream=True, auth=lambda request: request,
                      timeout=(8, 16), headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        data = response.raw.read(byte_limit + 1, decode_content=True)
        status = response.status_code
    if len(data) > byte_limit:
        raise ValueError("CNIG public response exceeded bounded byte limit")
    return data, {"status": status, "bytes": len(data), "sha256": sha256(data).hexdigest()}


def capabilities():
    body, receipt = get({"service": "WMS", "request": "GetCapabilities", "version": "1.3.0"},
                        250_000)
    root = ET.fromstring(body)
    layers = {}
    for node in root.findall(".//{*}Layer"):
        name = node.findtext("{*}Name")
        if name in {"vuelo_pnoa_2024", "vuelo_pnoa_2025"}:
            layers[name] = {"title": node.findtext("{*}Title"), "queryable": node.get("queryable") == "1"}
    if len(layers) != 2 or not all(item["queryable"] for item in layers.values()):
        raise ValueError("Expected both published queryable CNIG annual layers")
    return {**receipt, "layers": layers}


def query(year, anchor, lon, lat):
    delta = BBOX_HALF_WIDTH_DEGREES
    layer = f"vuelo_pnoa_{year}"
    params = {"service": "WMS", "request": "GetFeatureInfo", "version": "1.3.0",
              "CRS": "CRS:84", "bbox": f"{lon-delta},{lat-delta},{lon+delta},{lat+delta}",
              "width": 256, "height": 256, "i": 128, "j": 128,
              "layers": layer, "query_layers": layer, "styles": "", "feature_count": FEATURE_CAP,
              "info_format": "text/plain", "format": "image/png"}
    data, receipt = get(params, 40_000)
    text = data.decode("utf-8", errors="replace")
    if not text.startswith("GetFeatureInfo results:"):
        raise ValueError("Did not get documented WMS feature information")
    feature_ids = []
    dates = []
    layer_names = []
    for block in re.split(r"(?=^Layer ')", text, flags=re.M)[1:]:
        layer_name = re.match(r"Layer '([^']+)'", block)[1]
        layer_names.append(layer_name)
        if layer_name == f"PNOA{year}H":
            feature_ids.extend(re.findall(r"Feature (\d+):", block))
            dates.extend(re.findall(r"fecha_fotograma = '([^']+)'", block))
    if not feature_ids and not layer_names and "Search returned no results." not in text:
        raise ValueError("Unexpected empty WMS response")
    if len(dates) != len(feature_ids):
        raise ValueError("Each feature should provide a capture date")
    return {**receipt, "year": year, "anchor": anchor, "returned_features": len(feature_ids),
            "response_layers": layer_names,
            "possibly_capped": len(feature_ids) >= FEATURE_CAP,
            "capture_dates": sorted({datetime.strptime(item, "%d/%m/%Y").date().isoformat()
                                     for item in dates}), "ids": set(feature_ids)}


def inspect(cache, output):
    catalogue = {name: entry for path in sorted(cache.glob("cmr[0-9]*.json"))
                 for name, entry in json.loads(path.read_bytes()).items()}
    product, = [name for name in catalogue if name.startswith("S1C_IW_RAW__") and name.endswith("_1F23")]
    nominal = Polygon(max(catalogue[product]["points"], key=len))
    anchor_in_polygon = {name: nominal.covers(Point(point)) for name, point in ANCHORS.items()}
    if not all(anchor_in_polygon.values()):
        raise ValueError("A target coastline anchor is outside the locked nominal RAW footprint")
    queries = [(year, name, *xy) for year in (2024, 2025) for name, xy in ANCHORS.items()]
    queries.extend((2025, name, *xy) for name, xy in CONTROLS.items())
    with ThreadPoolExecutor(max_workers=6) as pool:
        summary = pool.submit(capabilities)
        feature_reads = [pool.submit(query, *search) for search in queries]
        results = [future.result() for future in feature_reads]
        available = summary.result()
    targets2025 = [result for result in results if result["year"] == 2025 and result["anchor"] in ANCHORS]
    targets2024 = [result for result in results if result["year"] == 2024]
    if not all(result["returned_features"] for result in results if result["anchor"] in CONTROLS):
        raise ValueError("Did not actually receive positive control frames")
    dates_2025 = sorted({date for result in targets2025 for date in result["capture_dates"]})
    matched_date = "2025-05-05" in dates_2025
    unique = len(set().union(*(result["ids"] for result in targets2024)))
    for row in results:
        del row["ids"]
    receipt = {"wms": WMS, "radar_mother": product,
               "previous_exact_harbor_iw3_clip_utc": "2025-05-05T18:01:50.352Z/2025-05-05T18:01:56.228Z",
               "nominal_polygon_anchor_checks": anchor_in_polygon, "capabilities": available,
               "feature_info": results, "feature_cap_per_request": FEATURE_CAP,
               "unique_2024_valencia_frame_metadata": unique,
               "2025_target_capture_dates": dates_2025,
               "2025_target_matching_date": matched_date,
               "transfer_bytes": available["bytes"] + sum(result["bytes"] for result in results),
               "new_airborne_pixel_bytes": 0, "new_native_echo_bytes": 0,
               "new_certified_whole_water_area_km2": 0}
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    inspect(args.cache, args.out)
