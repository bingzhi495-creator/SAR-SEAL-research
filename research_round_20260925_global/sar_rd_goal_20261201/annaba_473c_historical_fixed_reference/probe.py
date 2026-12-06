"""Probe two dated civilian jetty tips for optical and public Sentinel-1 catalogue support."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from io import RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer
import requests
from shapely.geometry import Point, shape
import tifffile


ROOT = Path(__file__).resolve().parent
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
OPTICAL = "https://earth-search.aws.element84.com/v1/search"
RAW = "S1B_IW_RAW__0SDV_20200628T172813_20200628T172846_022237_02A342_473C.SAFE"
ANCHORS = {"Jetee du Lion": (7.7820, 36.9034), "Jetee Sud": (7.7787, 36.9019)}
VIEW_BOUNDS = 7.771, 36.896, 7.791, 36.911
TOTAL_CAP = 6_000_000
GRD_S3 = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/6/28/IW/DV/"
          "S1B_IW_GRDH_1SDV_20200628T172813_20200628T172842_022237_02A342_E297/")


def public(url, params=None, cap=500_000):
    for direct in (True, False, True):
        try:
            with requests.Session() as session:
                session.trust_env = not direct
                with session.get(url, params=params, stream=True, auth=lambda req: req,
                                 headers={"Accept-Encoding": "identity"}, timeout=(8, 16)) as response:
                    response.raise_for_status()
                    body = response.raw.read(cap + 1, decode_content=True)
                    if len(body) > cap:
                        raise ValueError("Source exceeded its transfer cap")
                    return body, dict(url=response.url, bytes=len(body), status=response.status_code,
                                      sha256=sha256(body).hexdigest())
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if direct:
                continue
            raise
    raise ValueError("No anonymous source response")


class TiffRanges(RawIOBase):
    """Use strict S3 byte ranges and immutable ETag checks for the selected window."""
    def __init__(self, url):
        self.arm = requests.Session()
        self.arm.trust_env = False
        self.url = url
        self.name = urlsplit(url).path.rsplit("/", 1)[-1]
        self.position = 0
        self.receipts = []
        self.transferred = 0
        with self.arm.head(url, auth=lambda req: req, timeout=(8, 15)) as response:
            response.raise_for_status()
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, mode=SEEK_SET):
        self.position = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[mode] + offset
        if self.position < 0:
            raise ValueError("Invalid negative decimal offset")
        return self.position

    def close(self):
        self.arm.close()
        super().close()

    def get(self, offset, amount):
        if amount <= 0 or offset < 0 or amount + offset > self.size:
            raise ValueError("Invalid public TIFF range")
        if self.transferred + amount > TOTAL_CAP:
            raise ValueError("Exhausted compressed optical byte cap")
        end = offset + amount - 1
        headers = {"Range": f"bytes={offset}-{end}", "If-Match": self.etag, "Accept-Encoding": "identity"}
        with self.arm.get(self.url, auth=lambda req: req, headers=headers, stream=True, timeout=(7, 15)) as response:
            agreed_range = response.headers.get("Content-Range")
            if response.status_code != 206 or response.headers.get("ETag") != self.etag or agreed_range != f"bytes {offset}-{end}/{self.size}":
                raise ValueError("S3 did not return the requested immutable byte range")
            body = response.raw.read(amount + 1)
        if len(body) != amount:
            raise ValueError("Unexpected public TIFF fragment length")
        self.transferred += amount
        self.receipts.append(dict(content_range=agreed_range, sha256=sha256(body).hexdigest(), bytes=amount))
        return body

    @lru_cache(maxsize=16)
    def block(self, index):
        offset = index * 65536
        return self.get(offset, min(self.size - offset, 65536))

    def read(self, amount=-1):
        end = self.size if amount < 0 else min(self.position + amount, self.size)
        if end <= self.position:
            return b""
        start = self.position
        self.position = end
        low, high = start // 65536, (end - 1) // 65536
        return b"".join(self.block(index) for index in range(low, high + 1))[start - low * 65536:end - low * 65536]


def sar_check():
    query = {"$filter": ("Collection/Name eq 'SENTINEL-1' and contains(Name,'_022237_02A342_') and "
                        "ContentDate/Start ge 2020-06-28T17:27:20Z and ContentDate/Start le 2020-06-28T17:29:20Z"),
             "$select": "Name,Online,ContentDate,GeoFootprint", "$top": "70", "$count": "true"}
    body, evidence = public(CATALOGUE, query)
    result = json.loads(body)
    if result["@odata.count"] != len(result["value"]) or "@odata.nextLink" in result:
        raise ValueError("Sentinel-1 catalogue result incomplete")
    rows = []
    for entry in result["value"]:
        geometry = shape(entry["GeoFootprint"])
        rows.append(dict(name=entry["Name"], online=entry["Online"], date=entry["ContentDate"],
                         anchors_inside={name: geometry.covers(Point(*position)) for name, position in ANCHORS.items()}))
    return rows, evidence


def optical_catalogue():
    params = {"collections": "sentinel-2-l2a", "bbox": ",".join(map(str, VIEW_BOUNDS)),
              "datetime": "2020-06-18T00:00:00Z/2020-07-08T23:59:59Z", "limit": 40}
    payload, evidence = public(OPTICAL, params, 1_200_000)
    stac = json.loads(payload)
    context = stac.get("context", {})
    if len(stac["features"]) != context.get("matched") or len(stac["features"]) >= params["limit"]:
        raise ValueError("Incomplete Sentinel-2 STAC screen")
    rows = [dict(id=item["id"], utc=instant(item["properties"]["datetime"]),
                 tile_cloud_percent=item["properties"]["eo:cloud_cover"],
                 visual=item["assets"]["visual"]["href"])
            for item in stac["features"]
            if all(shape(item["geometry"]).covers(Point(*position)) for position in ANCHORS.values())]
    return sorted(rows, key=lambda row: row["utc"]), evidence


def instant(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def crop_visual(item, export):
    url = item["visual"]
    geod = Transformer.from_crs(4326, 32632, always_xy=True)
    left, bottom = geod.transform(*VIEW_BOUNDS[:2])
    right, top = geod.transform(*VIEW_BOUNDS[2:])
    with TiffRanges(url) as stream, tifffile.TiffFile(stream) as container:
        page = container.pages[0]
        tags = page.geotiff_tags
        if page.axes != "YXS" or page.samplesperpixel != 3 or int(tags["ProjectedCSTypeGeoKey"]) != 32632:
            raise ValueError("Unexpected three-band TCI image geometry")
        pixel_x, pixel_y = tags["ModelPixelScale"][:2]
        zero_x, zero_y = tags["ModelTiepoint"][3:5]
        x_start = int(np.floor((left - zero_x) / pixel_x))
        y_start = int(np.floor((zero_y - top) / pixel_y))
        x_stop = int(np.ceil((right - zero_x) / pixel_x))
        y_stop = int(np.ceil((zero_y - bottom) / pixel_y))
        tw, th = page.tilewidth, page.tilelength
        across = (page.imagewidth + tw - 1) // tw
        crop = np.zeros((y_stop - y_start, x_stop - x_start, 3), dtype=np.uint8)
        for cy in range(y_start // th, (y_stop - 1) // th + 1):
            for cx in range(x_start // tw, (x_stop - 1) // tw + 1):
                number = cy * across + cx
                fragment = stream.get(page.dataoffsets[number], page.databytecounts[number])
                decoded, _, _ = page.decode(fragment, number)
                tile = decoded[0]
                tx0, ty0 = cx * tw, cy * th
                lo_x, hi_x = max(x_start, tx0), min(x_stop, tx0 + tw)
                lo_y, hi_y = max(y_start, ty0), min(y_stop, ty0 + th)
                crop[lo_y-y_start:hi_y-y_start, lo_x-x_start:hi_x-x_start] = tile[lo_y-ty0:hi_y-ty0, lo_x-tx0:hi_x-tx0]
        coordinates = {}
        for name, position in ANCHORS.items():
            x, y = geod.transform(*position)
            coordinates[name] = [round((x - zero_x) / pixel_x - x_start, 3), round((zero_y - y) / pixel_y - y_start, 3)]
        if export:
            image = Image.fromarray(crop)
            image.save(export / f"{item['id']}.png")
        return dict(item=item["id"], url=url, datetime=item["utc"].isoformat(), object_bytes=stream.size,
                    etag=stream.etag, transferred=stream.transferred, read_receipts=stream.receipts,
                    resolution_m=[pixel_x, pixel_y], raster_shape=list(crop.shape), anchors_xy=coordinates,
                    sampled_raster_sha256=sha256(crop.tobytes()).hexdigest())


def grd_delivery_probe():
    results = {}
    for path, signature in (("measurement/iw-vv.tiff", b"II*\x00"), ("annotation/iw-vv.xml", b"<?xml")):
        url = GRD_S3 + path
        with requests.Session() as session:
            session.trust_env = False
            with session.get(url, stream=True, auth=lambda req: req, timeout=(8, 16),
                             headers={"Range": "bytes=0-100", "Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                actual = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not actual.startswith("bytes 0-100/"):
                    raise ValueError("Exact same-pass GRD archive failed HTTP range support")
                body = response.raw.read(102)
                if len(body) != 101 or not body.startswith(signature):
                    raise ValueError("GRD prefix signature differs from object type")
                results[path] = dict(url=url, status=response.status_code, content_range=actual,
                                     bytes=len(body), sha256=sha256(body).hexdigest())
    return results


def run(export=None):
    sar, sar_receipt = sar_check()
    raw, = [item for item in sar if item["name"] == RAW]
    rows, stac_receipt = optical_catalogue()
    raw_start = instant(raw["date"]["Start"])
    before = [row for row in rows if row["utc"] < raw_start]
    after = [row for row in rows if row["utc"] > raw_start]
    before_best = min(before, key=lambda row: ((raw_start - row["utc"]).total_seconds() // 60, row["tile_cloud_percent"]))
    after_best = min(after, key=lambda row: ((row["utc"] - raw_start).total_seconds() // 60, row["tile_cloud_percent"]))
    available = [crop_visual(scene, export) for scene in (before_best, after_best)]
    geod = Geod(ellps="WGS84")
    distance = geod.inv(*ANCHORS["Jetee du Lion"], *ANCHORS["Jetee Sud"])[2]
    return dict(acquisition=RAW, source_sar_catalogue=sar_receipt, sar=sar, source_optical_catalogue=stac_receipt,
                same_pass_grd_delivery=grd_delivery_probe(),
                catalogued_optical_past_and_future=len(rows), optical=available,
                optical_time_from_raw_s=[(scene["utc"] - raw_start).total_seconds() for scene in (before_best, after_best)],
                distance_between_points_m=round(distance, 2), anchors={key: dict(lng_lat=point, type="civil_fixed_structure_candidate")
                for key, point in ANCHORS.items()}, rfinject_science_bytes_read=0, scene_new_formal_score=None)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preview-directory", type=Path)
    args = parser.parse_args()
    result = run(args.preview_directory)
    (ROOT / "receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["optical_time_from_raw_s"], result["distance_between_points_m"], [(scene["item"], scene["transferred"], scene["anchors_xy"]) for scene in result["optical"]])
    print([x["name"] for x in result["sar"] if all(x["anchors_inside"].values())])
