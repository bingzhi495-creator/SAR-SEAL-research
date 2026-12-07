"""Read published Ravenna camera endpoints, port schedule and E642 acquisition metadata."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import fitz
from PIL import Image
import requests
from shapely.geometry import Point, Polygon

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
RAW_ID = "G2501362017-ASF"
GCA = "https://www.guardcostaus-ravenna.it"
GCA_PAGES = {"main": "webcam", "sea": "webcamlatomare", "north": "webcammololatonord",
             "west": "webcammololatoovest"}
SCHEDULE = ("https://assets.confartigianato.ra.it/archivio/news/4639/"
            "2022_03_31_Calendario_accosti_Crociere_Ravenna-2022_03_31_14_46.pdf")
REPORT_2022 = GCA + "/attivita/attivita-2020-2025/attivita-2022/"
INSTALLATION = GCA + "/2021/08/11/grazie-ad-anmi-la-gca-installa-unulteriore-webcam/"
POINTS = {"cruise_terminal_proxy": [12.28517, 44.49581],
          "harbour_entrance_proxy": [12.306, 44.4948]}
MARGIN_QUERY = {"collection_concept_id": "C2709161906-ASF",
                "temporal": "2022-10-06T05:19:38Z,2022-10-06T05:20:21Z",
                "bounding_box": "12.25,44.46,12.42,44.55", "page_size": 25}


def get(url, params=None, *, cap=512_000, prefix=None):
    headers = {"Accept-Encoding": "identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{prefix - 1}"
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, params=params, headers=headers, timeout=(6, 14), stream=True) as res:
            data = res.raw.read(prefix if prefix else cap + 1, decode_content=True)
            if not prefix and len(data) > cap:
                raise ValueError(f"Response exceeds limit: {url}")
            return data, {
                "url": res.url, "status": res.status_code, "bytes": len(data),
                "last_modified": res.headers.get("Last-Modified"),
                "content_range": res.headers.get("Content-Range"),
                "sha256": hashlib.sha256(data).hexdigest(),
            }


def spatial_coverage(record):
    polygon_entries = record["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    polygons = [Polygon([(p["Longitude"], p["Latitude"])
                         for p in entry["Boundary"]["Points"]]) for entry in polygon_entries]
    return {name: any(polygon.covers(Point(coord)) for polygon in polygons)
            for name, coord in POINTS.items()}


def observation(record):
    return {"id": record["meta"]["concept-id"], "product": record["umm"]["GranuleUR"],
            **record["umm"]["TemporalExtent"]["RangeDateTime"],
            "point_coverage": spatial_coverage(record)}


def published_cameras(page, url):
    html = BeautifulSoup(page, "html.parser")
    images = set()
    for tag in html.find_all("img", src=True) + html.find_all("a", href=True):
        href = urljoin(url, tag.get("src") or tag.get("href"))
        if re.fullmatch(r"/Webcam/[^/]+/[^/]+\.jpg", urlparse(href).path, flags=re.I):
            images.add(href)
    archive = [urljoin(url, tag["href"]) for tag in html.find_all("a", href=True)
               if re.search(r"archiv|recor|timelapse", tag["href"], re.I)]
    return sorted(images), sorted(set(archive))


def camera_prefix(url):
    data, receipt = get(url, prefix=8192)
    receipt["jpeg_soi"] = data.startswith(b"\xff\xd8\xff")
    if receipt["jpeg_soi"]:
        image = Image.open(BytesIO(data))
        receipt["dimensions"] = image.size
        exif = image.getexif()
        subcode = exif.get_ifd(34665)
        receipt["exif_original_datetime"] = subcode.get(36867) or exif.get(36867)
        receipt["exif_original_offset"] = subcode.get(36881) or exif.get(36881)
    return receipt


def schedule(data):
    dates = {"06/10/2022", "07/10/2022"}
    result = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for idx, page in enumerate(doc, 1):
            lines = page.get_text().splitlines()
            for line_no, line in enumerate(lines):
                if line not in dates or lines[line_no + 4] != "Azamara Journey":
                    continue
                date = datetime.strptime(line, "%d/%m/%Y")
                receipt = {"page": idx, "date": date.date().isoformat()}
                for name, time in zip(("ETB", "ETD"), lines[line_no + 2:line_no + 4]):
                    if time == "---":
                        receipt[name + "_local"] = None
                        receipt[name + "_utc"] = None
                    else:
                        hour, minute = map(int, time.split(":"))
                        local = date.replace(hour=hour, minute=minute, tzinfo=ZoneInfo("Europe/Rome"))
                        receipt[name + "_local"] = local.isoformat()
                        receipt[name + "_utc"] = local.astimezone(ZoneInfo("UTC")).isoformat()
                result.append(receipt)
        return len(doc), result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    targets = {key: (GCA + f"/MeteoPagine/{page}.html", None) for key, page in GCA_PAGES.items()}
    targets |= {"schedule": (SCHEDULE, None), "history": (REPORT_2022, None),
                "installation": (INSTALLATION, None),
                "cmr_raw": (CMR, {"concept_id": RAW_ID}), "cmr_bursts": (CMR, MARGIN_QUERY)}
    with ThreadPoolExecutor(max_workers=9) as pool:
        waiting = {key: pool.submit(get, *target) for key, target in targets.items()}
        results = {key: future.result() for key, future in waiting.items()}
        receipt = {key: meta for key, (_, meta) in results.items()}
        available = set()
        for key in GCA_PAGES:
            page, meta = results[key]
            jpg, archives = published_cameras(page, meta["url"])
            available.update(jpg)
            receipt[key].update(camera_links=jpg, potential_archive_links=archives)
        current = ["cam000.jpg", "nord000.jpg", "est000.jpg", "mare000.jpg"]
        selected = [next(url for url in sorted(available) if url.endswith("/" + name))
                    for name in current]
        receipt["camera_objects"] = list(pool.map(camera_prefix, selected))
    raw, = json.loads(results["cmr_raw"][0])["items"]
    assert raw["meta"]["concept-id"] == RAW_ID
    receipt["cmr_raw"]["observation"] = observation(raw)
    bursts = json.loads(results["cmr_bursts"][0])["items"]
    assert len(bursts) < MARGIN_QUERY["page_size"]
    receipt["cmr_bursts"]["observations"] = [observation(item) for item in bursts]
    schedule_pages, rows = schedule(results["schedule"][0])
    receipt["schedule"].update(pages=schedule_pages, records=rows)
    receipt["reference_points_lon_lat"] = POINTS
    receipt["coincident_public_camera_exposures_read"] = 0
    receipt["authoritative_actual_berth_events_read"] = 0
    receipt["new_independently_scoreable_km2"] = 0
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
