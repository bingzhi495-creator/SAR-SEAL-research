"""Recompute aggregate USCG-ENC reference support without reading any RD detections."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import fitz
import requests
from shapely.geometry import Point, shape


PUBLIC = Path(__file__).resolve().parent.parent
LIGHT_LIST = "https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V6_{}.pdf"
LIGHT_BYTES = {2024: 4_038_214, 2025: 3_996_754}
ENC = "https://gis.charttools.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer"
AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-{}.csv.zst"
AIS_BYTES = {"2025-02-02": 208_756_063, "2025-08-16": 275_007_987}
ENC_LAYERS = (1, 3, 6, 8, 11, 26, 56)
MATCH_DISTANCE_M = 15
COORDINATE = re.compile(r"(\d{2,3})-(\d\d)-(\d\d(?:\.\d+)?)([NW])\Z")
EXCLUDE = re.compile(r"\b(?:navy|naval|NWS|military|coast guard|USCG|ammunition|virtual)\b", re.I)
FIXED = re.compile(r"\b(?:post|piles?|monopile|tower|pier|jetty|breakwater|columnar base)\b", re.I)
TABLE_COLUMNS = {2024: ((49, 54), (88, 187), (389, 458)),
                 2025: ((27, 31), (54, 124), (295, 382))}


def read_json(path):
    return json.loads(path.read_bytes())


def read_url(url, max_bytes, params=None, headers=None, status=200):
    for proxy in (True, False, True):
        with requests.Session() as session:
            session.trust_env = proxy
            session.auth = lambda request: request
            try:
                with session.get(url, params=params, headers=headers, stream=True,
                                 timeout=(5, 12)) as reply:
                    if reply.status_code != status:
                        reply.raise_for_status()
                        raise ValueError(f"Unexpected HTTP {reply.status_code}: {url}")
                    payload = reply.raw.read(max_bytes + 1, decode_content=True)
                    if len(payload) > max_bytes:
                        raise ValueError(f"Public metadata exceeded byte cap: {url}")
                    return payload, reply.headers
            except requests.RequestException as error:
                failure = error
    raise failure


def coord(word):
    deg, minute, second, hemisphere = COORDINATE.fullmatch(word).groups()
    return (float(deg) + float(minute)/60 + float(second)/3600) * (-1 if hemisphere == "W" else 1)


def light_list(year):
    size = LIGHT_BYTES[year]
    url = LIGHT_LIST.format(year)
    data, _ = read_url(url, size)
    if len(data) != size:
        raise ValueError("Unexpected annual Light List length")
    id_col, name_col, structure_col = TABLE_COLUMNS[year]
    records = {}
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            words = page.get_text("words")
            row_headers = [word for word in words if id_col[0] <= word[0] < id_col[1] and
                           26 <= word[1] <= 760 and re.fullmatch(r"\d+(?:\.\d+)?", word[4])]
            row_headers.sort(key=lambda word: word[1])
            for position, header in enumerate(row_headers):
                y0 = header[1] - 0.5
                y1 = row_headers[position+1][1] - 0.5 if position+1 < len(row_headers) else 765
                row = [word for word in words if y0 <= word[1] < y1]
                points = [word[4] for word in row if COORDINATE.fullmatch(word[4])]
                if len(points) != 2 or not points[0].endswith("N") or not points[1].endswith("W"):
                    continue
                x, y = coord(points[1]), coord(points[0])
                if not (-118.4 < x < -118.05 and 33.54 < y < 33.89):
                    continue
                name = " ".join(word[4] for word in row if name_col[0] <= word[0] < name_col[1])
                structure = " ".join(word[4] for word in row if structure_col[0] <= word[0] < structure_col[1])
                desc = f"{name} {structure}"
                if not name.strip() or EXCLUDE.search(desc):
                    continue
                role = "moored_aid_buoy" if re.search(r"\bbuoy\b", name, flags=re.I) else "fixed_structure"
                if role == "fixed_structure" and not FIXED.search(structure):
                    continue
                key = header[4]
                if key in records:
                    raise ValueError("Duplicate regional LLNR")
                records[key] = (x, y, role, name, page.number + 1)
        page_count = len(doc)
    if len(records) < 10:
        raise ValueError(f"The annual parser found too few regional Light List records for {year}")
    return records, {"url": url, "bytes": size, "sha256": sha256(data).hexdigest(), "pages": page_count}


def chart_layer(layer, envelope):
    params = dict(f="json", where="1=1", geometry=envelope, geometryType="esriGeometryEnvelope",
                  inSR="4326", outSR="4326", spatialRel="esriSpatialRelIntersects", returnGeometry="true",
                  outFields="OBJNAM,INFORM,SORDAT,SORIND")
    raw, _ = read_url(f"{ENC}/{layer}/query", 192 << 10, params=params)
    reply = json.loads(raw)
    if "error" in reply or reply.get("exceededTransferLimit"):
        raise ValueError(f"Official ENC layer failed or was incomplete: {layer}")
    points = []
    for feature in reply["features"]:
        att = feature["attributes"]
        desc = ' '.join(str(att.get(k) or '') for k in ("OBJNAM", "INFORM"))
        source_day = str(att.get("SORDAT") or "")
        if EXCLUDE.search(desc) or not re.fullmatch(r"\d{8}", source_day):
            continue
        pos = feature["geometry"]
        points.append((pos["x"], pos["y"], layer, source_day))
    return points, {"url": f"{ENC}/{layer}/query", "returned": len(reply["features"]),
                    "eligible_with_full_source_date": len(points), "bytes": len(raw)}


def ais_prefix(date):
    url = AIS.format(date)
    payload, headers = read_url(url, 128, headers={"Range": "bytes=0-127", "Accept-Encoding": "identity"},
                                status=206)
    expected = f"bytes 0-127/{AIS_BYTES[date]}"
    if not len(payload) == 128 or headers.get("Content-Range") != expected or not payload.startswith(b"\x28\xb5\x2f\xfd"):
        raise ValueError(f"Unexpected AIS object extent, exact range or compression: {date}")
    return {"url": url, "bytes": len(payload), "status": 206, "content_range": expected,
            "etag": headers.get("ETag"), "sha256": sha256(payload).hexdigest()}


def spatial_counts(rows, polygon, covers, charts, date, geod):
    present = Counter()
    historical = Counter()
    corroborated = Counter()
    page_pairs = set()
    distances = []
    for x, y, role, _, page, before_distance, before_page in rows:
        if not covers(polygon, x, y):
            continue
        present[role] += 1
        if before_distance is None:
            continue
        historical[role] += 1
        page_pairs.add((before_page, page))
        # Floating aids are matched to the appropriate ENC buoy classes. A light point on
        # a registered buoy does not independently corroborate its platform type.
        valid_layers = (6, 8) if role == "moored_aid_buoy" else (1, 3, 11, 26, 56)
        nearby = [geod.inv(x, y, a, b)[2] for a, b, layer, source_day in charts
                  if layer in valid_layers and source_day <= date.replace("-", "")]
        if nearby and min(nearby) <= MATCH_DISTANCE_M:
            corroborated[role] += 1
            distances.append(min(nearby))
    roles = ("fixed_structure", "moored_aid_buoy")
    return {"annual_2025": {role: present[role] for role in roles},
            "confirmed_2024_2025": {role: historical[role] for role in roles},
            "confirmed_2024_2025_and_nearby_eligible_ENC": {role: corroborated[role] for role in roles},
            "largest_ENC_distance_m": max(distances, default=None),
            "historical_annual_PDF_page_pairs": sorted(page_pairs)}


def main(geo_path):
    sys.path[:0] = [str(geo_path), str(PUBLIC / "unscored_short_cphd_reference")]
    from admit import official_support
    from pyproj import Geod

    geod = Geod(ellps="WGS84")
    case, = (item for item in read_json(PUBLIC / "newark_march19_bounded_rd" / "intake.json")["items"]
             if item["date"] == "2025-02-02")
    aug = read_json(PUBLIC / "long_beach_aug16_pvp_intake" / "intake.json")
    with ThreadPoolExecutor(max_workers=5) as pool:
        support_future = pool.submit(official_support, case)
        aug_future = pool.submit(read_url, aug["stac"], 16 << 10)
        old_future = pool.submit(light_list, 2024)
        new_future = pool.submit(light_list, 2025)
        ais_future = pool.submit(lambda: {date: ais_prefix(date) for date in AIS_BYTES})
        support, feb_foot, feb_water, to_utm = support_future.result()
        aug_raw, _ = aug_future.result()
        aug_foot = shape(json.loads(aug_raw)["geometry"])
        old, old_receipt = old_future.result()
        current, current_receipt = new_future.result()
        ais = ais_future.result()
    if support["count_common_modeled_core"] != 19_881 or support["signal_bytes_read"] != 0:
        raise ValueError("Original February metadata-only water support has changed")
    paired = []
    for key, record in current.items():
        x, y, role, _, _ = record
        distance, page = None, None
        if key in old and old[key][2] == role and old[key][3].casefold() == record[3].casefold():
            a, b, _, _, old_page = old[key]
            shift = geod.inv(x, y, a, b)[2]
            if shift <= MATCH_DISTANCE_M:
                distance, page = shift, old_page
        paired.append((*record, distance, page))
    result = {"sources": {"2024_USCG": old_receipt, "2025_USCG": current_receipt, "NOAA_ENC": ENC,
                          "February_stac": support["stac"], "August_stac": aug["stac"],
                          "August_stac_bytes": len(aug_raw), "official_AIS_prefix_access": ais},
              "february_metadata_only_water_km2": support["area_common_modeled_core_km2"],
              "february_metadata_only_water_cells": support["count_common_modeled_core"],
              "february_CPHDApertureUTC": support["pvp_clock"], "february_metadata_bytes": support["radar_metadata_bytes"],
              "ship_reference_promoted": 0, "formal_accepted_sea_area_km2": 0, "signal_bytes_read": 0,
              "detection_candidates_read": False, "reference_positions_written": False, "cases": {}}
    for date, foot in (("2025-02-02", feb_foot), ("2025-08-16", aug_foot)):
        bounds = ','.join(map(str, foot.buffer(.00025).bounds))
        with ThreadPoolExecutor(max_workers=7) as pool:
            futures = [pool.submit(chart_layer, layer, bounds) for layer in ENC_LAYERS]
            replies = [future.result() for future in futures]
        charts = [point for items, _ in replies for point in items]
        case_out = {"footprint_geodesic_km2": abs(geod.geometry_area_perimeter(foot)[0])/1e6,
                    "NOAA_ENC": [receipt for _, receipt in replies]}
        case_out["provider_nominal_footprint"] = spatial_counts(
            paired, foot, lambda polygon, x, y: polygon.covers(Point(x, y)), charts, date, geod)
        if date == "2025-02-02":
            case_out["common_modeled_water"] = spatial_counts(
                paired, feb_water, lambda polygon, x, y: polygon.covers(Point(*to_utm.transform(x, y))),
                charts, date, geod)
        result["cases"][date] = case_out
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("geodesy_dependency_path", type=Path)
    main(parser.parse_args().geodesy_dependency_path)
