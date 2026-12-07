"""Bounded, anonymous EXIF and scene-footprint audit for published civil photos."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlencode, unquote, urlsplit

from bs4 import BeautifulSoup
from PIL import Image
import requests
from shapely.geometry import Point, Polygon


BLOG = "https://wobiektywieshipspottera.blogspot.com/"
GALLERIES = {
    "civil_tug": BLOG + "2023/03/z-cyklu-holowniki-cz-103-raduga-orion.html",
    "civil_firefighting_boat": BLOG + "2019/10/z-cyklu-jednostki-pozarnicze-cz-8.html?m=0",
}
CMR = "https://cmr.earthdata.nasa.gov/search/concepts/"
SCENES = {"raw_115f": "G2711966176-ASF", "iw1_gdynia": "G2711997975-ASF"}
PORT_AUTHORITY = "https://www.portgdansk.pl/en/business/general-information/"
ANCHOR = Point(18 + 39 / 60, 54 + 25 / 60)
PASS = datetime.fromisoformat("2023-06-15T16:28:42.588+00:00")
LOCAL = timezone(timedelta(hours=2))
PARTIAL_BYTES = 65536
HTML_LIMIT = 524288
CMR_LIMIT = 32768
EXPECTED_COUNTS = {"civil_tug": 8, "civil_firefighting_boat": 2}


def fetch(url, limit, *, prefix=False):
    headers = {"Accept-Encoding": "identity", "User-Agent": "CivilPhotoClockAudit/1.0"}
    if prefix:
        headers["Range"] = f"bytes=0-{limit - 1}"
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, headers=headers, stream=True, allow_redirects=False,
                         timeout=(10, 15)) as response:
            expected_status = 206 if prefix else 200
            if response.status_code != expected_status:
                raise RuntimeError(f"{url}: expected HTTP {expected_status}, received "
                                   f"{response.status_code}")
            content_range = response.headers.get("Content-Range")
            if prefix and not re.fullmatch(rf"bytes 0-{limit - 1}/\d+",
                                          content_range or ""):
                raise RuntimeError(f"{url}: invalid range {content_range}")
            payload = response.raw.read(limit if prefix else limit + 1,
                                        decode_content=True)
            if (prefix and len(payload) != limit) or len(payload) > limit:
                raise RuntimeError(f"{url}: unexpected bytes read: {len(payload)}")
            receipt = {"http": response.status_code, "bytes": len(payload),
                       "sha256": sha256(payload).hexdigest()}
            if prefix:
                receipt["content_range"] = content_range
    return payload, receipt


def album(item):
    name, url = item
    payload, receipt = fetch(url, HTML_LIMIT)
    page = BeautifulSoup(payload, "html.parser")
    needle = "Gda\u0144sk 15.06.2023"
    captions = page.find_all(string=lambda text: text and needle in text)
    if len(captions) != 1:
        raise RuntimeError(f"{name}: expected one matching original-language caption")
    caption = captions[0]
    urls = []
    for element in caption.find_all_next(["a", "span"]):
        if element.name == "span" and "Aktualizacja" in element.get_text():
            break
        href = element.get("href", "")
        parsed = urlsplit(href)
        if (parsed.scheme == "https" and parsed.hostname == "blogger.googleusercontent.com"
                and parsed.path.startswith("/img/") and href not in urls):
            urls.append(href)
    if len(urls) != EXPECTED_COUNTS[name]:
        raise RuntimeError(f"{name}: found {len(urls)} frames")
    return name, {"source": url, "page": receipt, "frame_urls": urls}


def photo(url):
    payload, receipt = fetch(url, PARTIAL_BYTES, prefix=True)
    with Image.open(BytesIO(payload)) as image:
        exif = image.getexif()
        exposure = exif.get_ifd(34665)
        raw_clock = exposure.get(36867)
        declared_offset = exposure.get(36881)
        gps = exif.get_ifd(34853)
        if not raw_clock:
            raise RuntimeError(f"{url}: missing EXIF original capture time")
        capture = datetime.strptime(raw_clock, "%Y:%m:%d %H:%M:%S")
        return {
            "file": unquote(urlsplit(url).path.split("/")[-1]),
            "image_format": image.format,
            "published_dimensions": list(image.size),
            "receipt": receipt,
            "exif_datetime_original": capture.isoformat(),
            "exif_offset_time_original": declared_offset,
            "gps_ifd_present": bool(gps),
            "gps_fix_present": bool(1 in gps and 2 in gps and 3 in gps and 4 in gps),
            "gps_utc_fields_present": bool(7 in gps and 29 in gps),
            "offset_utc_assumption_s": (capture.replace(tzinfo=timezone.utc) - PASS).total_seconds(),
            "offset_local_cest_assumption_s": (capture.replace(tzinfo=LOCAL) - PASS).total_seconds(),
        }


def covers_anchor(scene):
    polygons = []
    for group in scene["polygons"]:
        for ring in group:
            points = [float(coord) for coord in ring.split()]
            polygons.append(Polygon(zip(points[1::2], points[::2])))
    if not all(polygon.is_valid for polygon in polygons):
        raise RuntimeError("Invalid official footprint")
    return any(polygon.covers(ANCHOR) for polygon in polygons)


def footprint(item):
    role, concept = item
    url = f"{CMR}{concept}.json"
    payload, receipt = fetch(url, CMR_LIMIT)
    scene = json.loads(payload)
    return role, {
        "source": url,
        "receipt": receipt,
        "granule": scene.get("producer_granule_id", scene.get("title")),
        "time_utc": [scene["time_start"], scene["time_end"]],
        "official_port_anchor_covered": covers_anchor(scene),
    }


def local_bursts():
    query = {
        "collection_concept_id": "C2709161906-ASF",
        "point": f"{ANCHOR.x:.7f},{ANCHOR.y:.10f}",
        "temporal": "2023-06-15T16:28:12Z,2023-06-15T16:28:47Z",
        "page_size": 20,
    }
    url = "https://cmr.earthdata.nasa.gov/search/granules.json?" + urlencode(query)
    payload, receipt = fetch(url, CMR_LIMIT)
    entries = json.loads(payload)["feed"]["entry"]
    bursts = []
    for item in entries:
        sources = [link["href"] for link in item["links"]
                   if "048999_05E471" in link["href"] and link["href"].endswith(".xml")]
        if (item["orbit_calculated_spatial_domains"] != [{"orbit_number": "48999"}]
                or len(sources) != 1 or not covers_anchor(item)):
            raise RuntimeError("Unexpected local burst, acquisition, or footprint")
        bursts.append({"cmr": item["id"], "title": item["title"],
                       "time_utc": [item["time_start"], item["time_end"]],
                       "official_port_anchor_covered": True,
                       "annotation_locator": sources[0]})
    if {item["cmr"] for item in bursts} != {"G2712001621-ASF", "G2712001627-ASF"}:
        raise RuntimeError("Local burst catalogue changed")
    return {"source": url, "receipt": receipt, "entries": bursts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        local = pool.submit(local_bursts)
        galleries = dict(pool.map(album, GALLERIES.items()))
        footprints = dict(pool.map(footprint, SCENES.items()))
        for gallery in galleries.values():
            gallery["frames"] = list(pool.map(photo, gallery.pop("frame_urls")))

    anchor_payload, anchor_receipt = fetch(PORT_AUTHORITY, HTML_LIMIT)
    port_text = BeautifulSoup(anchor_payload, "html.parser").get_text(" ", strip=True)
    if not all(piece in port_text for piece in ("25'N", "39'E")):
        raise RuntimeError("Published coordinate text changed")
    frames = [frame for gallery in galleries.values() for frame in gallery["frames"]]
    if any(frame["exif_offset_time_original"] or frame["gps_ifd_present"] for frame in frames):
        raise RuntimeError("Unexpected stronger time/location support; assess before reuse")
    port_bursts = local.result()
    earliest_burst = min(datetime.fromisoformat(entry["time_utc"][0].replace("Z", "+00:00"))
                         for entry in port_bursts["entries"])
    camera_clocks = [datetime.fromisoformat(frame["exif_datetime_original"]) for frame in frames]
    local_gaps = {
        key: min(abs((clock.replace(tzinfo=tz) - earliest_burst).total_seconds())
                 for clock in camera_clocks)
        for key, tz in (("utc_clock_s", timezone.utc), ("warsaw_cest_clock_s", LOCAL))
    }
    result = {
        "protocol": "115F civil photography clock screen, 2023-06-15",
        "comparison_instant_utc": PASS.isoformat(),
        "comparison_instant_basis": "previously measured Gdynia 64-pulse IW1 window midpoint",
        "time_assumptions": ["camera clock displayed UTC", "camera clock displayed Warsaw CEST"],
        "port_authority_anchor": {"source": PORT_AUTHORITY, "receipt": anchor_receipt,
                                  "semantic": "general Port Gdansk location, never a camera or vessel fix"},
        "footprints": footprints,
        "port_anchor_local_catalogue": port_bursts,
        "galleries": galleries,
        "summary": {
            "frames": len(frames),
            "actual_jpeg_bytes": sum(frame["receipt"]["bytes"] for frame in frames),
            "earliest_exif_clock": min(frame["exif_datetime_original"] for frame in frames),
            "latest_exif_clock": max(frame["exif_datetime_original"] for frame in frames),
            "closest_abs_offset_utc_s": min(abs(f["offset_utc_assumption_s"]) for f in frames),
            "closest_abs_offset_cest_s": min(abs(f["offset_local_cest_assumption_s"]) for f in frames),
            "closest_abs_offset_to_first_e297_burst_start": local_gaps,
            "scoreable_ships_added": 0,
            "scoreable_water_sq_km_added": 0,
        },
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

