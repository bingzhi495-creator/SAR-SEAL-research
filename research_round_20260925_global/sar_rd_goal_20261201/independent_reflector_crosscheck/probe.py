"""Verify public surveyed reflector catalogues against the RFInject mother footprints."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import requests
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent
SOURCES = {
    "rfinject": ("https://huggingface.co/datasets/RFInject/v1/resolve/main/RFInject.csv", 600000),
    "ceos": ("https://calvalportal.ceos.org/documents/10136/26472/CEOS-reference-targets.kml/"
             "be2807cf-2b33-45ca-932f-a91ddc0d2cb1", 100000),
    "bgs": ("https://calvalportal.ceos.org/documents/10136/26472/BGS_corner_reflectors16.csv/"
            "1933a7a3-bbb1-4df0-84e0-89e8bf91ac0b", 4000),
    "ga": ("https://d28rz98at9flks.cloudfront.net/144217/QLD_corner_reflector_positions_GDA2020.txt", 8000),
    "ga_metadata": ("https://d28rz98at9flks.cloudfront.net/144217/"
                    "QLD_corner_reflector_positions_GDA2020_metadata.txt", 4000),
}
HIST = "https://geoservices.bayern.de/od/wms/histdop/v1/histdop"
CURRENT = "https://geoservices.bayern.de/od/wms/dop/v1/dop20"
BBOX = "12.87565,49.1436,12.88095,49.1458"
SITE = Point(12.8783, 49.1447)


def read(url, cap, params=None):
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params=params, stream=True, timeout=(7, 13)) as response:
            response.raise_for_status()
            body = response.raw.read(cap + 1, decode_content=True)
            if not 0 < len(body) <= cap:
                raise ValueError("Unexpected anonymous public body size")
            return body, {"url": url, "http_status": response.status_code, "bytes": len(body),
                          "sha256": sha256(body).hexdigest()}


def csv_rows(body):
    return list(csv.DictReader(StringIO(body.decode("utf-8-sig"))))


def ceos_targets(body):
    source = ET.fromstring(body)
    for node in source.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    result = []
    for placemark in source.iter("Placemark"):
        coords = placemark.findtext("Point/coordinates")
        if coords:
            lon, lat, *_ = coords.strip().split(",")
            result.append((placemark.findtext("name"), Point(float(lon), float(lat))))
    return result


def bgs_targets(body):
    return [(r["Name"], Point(float(r["Longitude"]), float(r["Latitude"]))) for r in csv_rows(body)]


def ga_targets(body):
    rows = [line.split() for line in body.decode("utf-8-sig").splitlines()[1:] if line.strip()]
    if not all(len(row) == 12 and row[0].endswith("-CRApex") for row in rows):
        raise ValueError("GA apex release layout changed")
    return [(row[0], Point(float(row[2]), float(row[1]))) for row in rows]


def ortho(year):
    service, layer = (CURRENT, "by_dop20c") if year is None else (HIST, f"by_dop_{year}_h")
    info = "by_dop20_info" if year is None else f"{layer}_info"
    base = {"SERVICE": "WMS", "VERSION": "1.1.1", "STYLES": "", "BBOX": BBOX, "SRS": "EPSG:4326",
            "WIDTH": 1900, "HEIGHT": 1220, "FORMAT": "image/jpeg"}
    pixels, map_receipt = read(service, 360000, dict(base, REQUEST="GetMap", LAYERS=layer))
    if pixels[:2] != b"\xff\xd8":
        raise ValueError("WMS returned a non-JPEG body")
    date, date_receipt = read(service, 2048, dict(base, REQUEST="GetFeatureInfo", LAYERS=info, QUERY_LAYERS=info,
                                               X=950, Y=610, INFO_FORMAT="text/plain"))
    dates = re.findall(rb"\b\d{2}\.\d{2}\.\d{4}\b", date)
    acquired, = sorted(set(dates))
    return {"acquisition_day_month_year": acquired.decode("ascii"), "layer": layer, "map": map_receipt,
            "acquisition_metadata": date_receipt, "map_query_base": base}


def main(with_ortho):
    with ThreadPoolExecutor(5) as pool:
        tasks = {key: pool.submit(read, *definition) for key, definition in SOURCES.items()}
        optical = [pool.submit(ortho, year) for year in (2010, 2024, None)] if with_ortho else []
        fetched = {key: job.result() for key, job in tasks.items()}
        maps = [job.result() for job in optical]
    bodies = {key: value[0] for key, value in fetched.items()}
    if b"GRS80" not in bodies["ga_metadata"] or b"Velocity" not in bodies["ga_metadata"]:
        raise ValueError("Official GA coordinate-frame metadata changed")
    footprints = [(row["Name"], shape(ast.literal_eval(row["GeoFootprint"]))) for row in csv_rows(bodies["rfinject"])]
    collections = {k: parse(bodies[k]) for k, parse in
                   (("ceos", ceos_targets), ("bgs", bgs_targets), ("ga", ga_targets))}
    results = {}
    for name, targets in collections.items():
        pairs = [(label, acquisition) for label, point in targets for acquisition, area in footprints
                 if area.covers(point)]
        results[name] = dict(target_points=len(targets), rf_polygon_overlaps=len(pairs), pairs=pairs)
    verified = [acquisition for acquisition, area in footprints if area.covers(SITE)]
    result = dict(receipts={key: value[1] for key, value in fetched.items()}, total_rf_footprints=len(footprints),
                  reflector_catalogue_coverage=results, wettzell_site_only_rf_mothers=verified,
                  wettzell_optical_maps=maps, radar_sample_bytes=0, surveyed_wettzell_apex_available=False,
                  raw_timing_transfer_score=None)
    outfile = HERE / "crosscheck.json"
    outfile.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(json.dumps({"footprints": len(footprints), "wettzell_mothers": len(verified), "targets": results,
                      "orthophoto_dates": [p["acquisition_day_month_year"] for p in maps]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orthophotos", action="store_true", help="verify the small public WMS metadata and images in RAM")
    main(parser.parse_args().orthophotos)
