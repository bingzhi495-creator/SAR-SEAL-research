"""Anonymous official historical-camera boundaries against ordinary public IW footprints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys

from PIL import Image
import requests
from shapely.geometry import Point

BASE = "https://mobvaer.kystverket.no/v4/"
WCMC = "https://www.wcmc.wales/coastsnap-sites/"
WELSH = {"pembrey-harbour": (-4.313, 51.661), "burry-port-lighthouse": (-4.25, 51.68),
         "laugharne": (-4.465, 51.775)}
WCMC_ARCHIVE_CONTROL = (
    "https://static.wixstatic.com/media/d0d240_79cd6c4c54d840d1b739a1346c0098f3~mv2.jpg"
    "/v1/fill/w_187%2Ch_141%2Cq_75%2Cenc_avif%2Cquality_auto/"
    "d0d240_79cd6c4c54d840d1b739a1346c0098f3~mv2.jpg"
)


def read(url, params=None, *, use_proxy=False, maximum=240_000, prefix=False):
    headers = {"Accept-Encoding": "identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{maximum-1}"
    with requests.Session() as session:
        session.trust_env = use_proxy
        session.auth = lambda request: request
        with session.get(url, params=params, stream=True, timeout=(7, 12),
                         headers=headers) as r:
            data = r.raw.read(maximum if prefix else maximum + 1, decode_content=True)
            if not prefix and len(data) > maximum:
                raise ValueError("Response exceeds byte budget")
            return data, {"url": r.url, "status": r.status_code, "bytes": len(data),
                          "content_range": r.headers.get("Content-Range"),
                          "sha256": sha256(data).hexdigest()}


def read_again(url, params=None):
    try:
        return read(url, params)
    except requests.RequestException:
        return read(url, params)


def station_cameras(record):
    _, meta = read_again(BASE + f"stations/{record['id']}/cameras")
    return record | {"response": meta}


def gallery(slug, footprint):
    data, meta = read(WCMC + slug, use_proxy=True, maximum=1_500_000)
    ts = sorted(set(re.findall(rb"20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}-[0-9]{2}-[0-9]{2}(?=_[A-Za-z])", data)))
    return meta | {"visible_label_count": len(ts), "earliest_visible_label": ts[0].decode(),
                   "latest_visible_label": ts[-1].decode(), "labels_on_20201203": sum(
                       row.startswith(b"2020-12-03") for row in ts),
                   "raw_point_matches": [k for k, v in footprint.items()
                                         if v.covers(Point(WELSH[slug]))]}


def describe_frame(jpeg, meta):
    if not jpeg.startswith(b"\xff\xd8"):
        raise ValueError("Expected JPEG for published Pembrey control")
    image = Image.open(BytesIO(jpeg))
    exif = image.getexif()
    original = exif.get_ifd(34665)
    meta.update(dimensions=image.size, exif_original_datetime=original.get(36867),
                exif_original_offset=original.get(36881))
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("public_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.public_root / "continuation_public" /
                           "sarfish_holdout_honduras_reference"))
    from probe import registry
    footprint = registry(args.public_root / "independent_pass_inventory" / "catalog_cache")
    data, station_meta = read_again(BASE + "stations")
    stations = json.loads(data)
    matching_stations = []
    for row in stations:
        if not row["Latitude"] or not row["Longitude"]:
            continue
        point = Point(row["Longitude"], row["Latitude"])
        matches = [key for key, value in footprint.items() if value.covers(point)]
        if matches:
            matching_stations.append({"id": row["Id"], "raw_names": matches})
    archive_endpoints = {"narvik_time_index":
                         (BASE + "stations/1235049/cameras/1/image/log",
                          {"from": "2019-06-10T05:26:00Z", "to": "2019-06-10T05:33:00Z"}),
                         "narvik_dated_image":
                         (BASE + "stations/1235049/cameras/1/image/2019-06-10T05:30:00Z", None)}
    with ThreadPoolExecutor(max_workers=6) as pool:
        gallery_tasks = {k: pool.submit(gallery, k, footprint) for k in WELSH}
        camera_tasks = {k: pool.submit(read_again, *v) for k, v in archive_endpoints.items()}
        frame = pool.submit(read, WCMC_ARCHIVE_CONTROL, use_proxy=True, maximum=16384, prefix=True)
        full = pool.submit(read, WCMC_ARCHIVE_CONTROL.split("/v1/", 1)[0], use_proxy=True,
                           maximum=16384, prefix=True)
        camera_lists = list(pool.map(station_cameras, matching_stations))
        galleries = {k: v.result() for k, v in gallery_tasks.items()}
        test_archive_endpoints = {k: v.result()[1] for k, v in camera_tasks.items()}
        frame_meta = describe_frame(*frame.result())
        full_meta = describe_frame(*full.result())
    data = {"raw_roster_count": len(footprint), "station_count": len(stations),
            "station_catalogue": station_meta, "camera_catalogues": camera_lists,
            "dated_camera_endpoints": test_archive_endpoints,
            "wcmc_visible_galleries": galleries, "pembrey_public_control": frame_meta,
            "pembrey_untransformed_cdn_control": full_meta,
            "synchronous_images_read": 0, "new_scoreable_area_km2": 0}
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
