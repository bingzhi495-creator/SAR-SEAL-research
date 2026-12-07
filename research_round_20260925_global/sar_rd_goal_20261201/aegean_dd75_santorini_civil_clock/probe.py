"""Check the Santorini DD75 clock, local echo, and independent civil source."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import requests
from shapely.geometry import Point, Polygon
import zstandard


CMR = "https://cmr.earthdata.nasa.gov/search/concepts/"
RAW = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
       "s1a-iw-raw-s-vv-20221025t161527-20221025t161559-045601-0573d8.zarr/burst_1/")
PORT = ("https://berth-allocation.santoriniports.gr/berth_allocation_data/"
        "ArrivalsMonthly?m=10&y=2022")
BLOG = "https://mrsakwok.blogspot.com/2023/02/"
PARTS = {part: BLOG + f"santorini-25102022-part-{part}.html" for part in ("a", "b")}
ANCHOR = Point(25.425, 36.418)
SITE_LOCAL = timezone(timedelta(hours=3))
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)


def iso(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def read(url, cap, *, prefix=False):
    headers = {"Accept-Encoding": "identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{cap - 1}"
    with requests.Session() as session:
        session.auth = lambda r: r
        with session.get(url, timeout=(10, 20), headers=headers, stream=True) as response:
            content_range = response.headers.get("Content-Range")
            if prefix and not re.fullmatch(rf"bytes 0-{cap - 1}/\d+", content_range or ""):
                raise RuntimeError(f"Range failure {response.status_code}, {content_range}: {url}")
            data = response.raw.read(cap if prefix else cap + 1, decode_content=True)
            if response.status_code != (206 if prefix else 200) or len(data) > cap:
                raise RuntimeError(f"Unexpected HTTP {response.status_code} {len(data)} bytes: {url}")
    proof = {"http": response.status_code, "bytes": len(data), "sha256": sha256(data).hexdigest()}
    if prefix:
        proof["content_range"] = content_range
    return data, proof


def granule(concept):
    url = f"{CMR}{concept}.json"
    data, proof = read(url, 32768)
    doc = json.loads(data)
    rings = []
    for group in doc["polygons"]:
        for ring in group:
            v = [float(value) for value in ring.split()]
            rings.append(Polygon(zip(v[1::2], v[::2])))
    return {"url": url, "receipt": proof, "name": doc.get("producer_granule_id", doc.get("title")),
            "time_utc": [doc["time_start"], doc["time_end"]],
            "covers_old_port_water_reference": any(p.covers(ANCHOR) for p in rings)}


def echo():
    header, header_proof = read(RAW + "zarr.json", 4096, prefix=True)
    first_json = header[header.index(b'"metadata"'):].split(b"\n      },", 1)[0]
    first = json.loads(first_json[first_json.index(b"{"):] + b"}")
    gps = first["coarse_time"] + first["fine_time"]
    acquisition = GPS_EPOCH + timedelta(seconds=gps - 18)
    if first["swath_number"] != 10 or first["signal_type"] or first["error_flag"]:
        raise RuntimeError("Expected good IW1 echo packet")
    metadata, metadata_proof = read(RAW + "echo/zarr.json", 8192)
    zarr = json.loads(metadata)
    codecs = [block["name"] for block in zarr["codecs"]]
    if codecs != ["bytes", "zstd"] or zarr["data_type"] != "complex64":
        raise RuntimeError("Unexpected array codecs")
    shape = zarr["chunk_grid"]["configuration"]["chunk_shape"]
    data, proof = read(RAW + "echo/c/0/0", 400000)
    unpacked = zstandard.ZstdDecompressor().decompress(data, max_output_size=8 * int(np.prod(shape)))
    window = np.frombuffer(unpacked, dtype="<c8").reshape(shape)
    return {"base_url": RAW, "first_packet_time_utc": acquisition.isoformat(),
            "swath_number": first["swath_number"], "complete_shape": zarr["shape"],
            "chunk_shape": shape, "finite": int(np.isfinite(window).sum()),
            "nonzero": int(np.count_nonzero(window)), "header_prefix": header_proof,
            "array_metadata": metadata_proof, "actual_echo_chunk": proof}


def port():
    data, proof = read(PORT, 65536)
    trs = BeautifulSoup(data, "html.parser").select("tr")
    rows = [[cell.get_text(" ", strip=True) for cell in tr.select("td")] for tr in trs]
    individual = [row for row in rows if len(row) == 9 and row[1] == "25/10/2022"]
    if len(individual) != 1:
        raise RuntimeError("Planning list for day differs")
    _, day, ship, arrive, _, depart, _, _, _ = individual[0]
    return {"url": PORT, "receipt": proof,
            "planning_month_rows": sum(len(row) == 9 and row[0].isdigit() for row in rows),
            "planning_day_rows": len(individual), "public_ship_name": ship,
            "arrival_and_departure_eest": [arrive, depart], "local_date": day}


def album(item):
    part, url = item
    content, receipt = read(url, 262144)
    post = BeautifulSoup(content, "html.parser").select_one(".post-body")
    urls = []
    for anchor in post.select("a:has(img)"):
        addr = anchor.get("href", "")
        u = urlsplit(addr)
        if u.scheme == "https" and u.hostname in {"blogger.googleusercontent.com",
                                                   "1.bp.blogspot.com", "2.bp.blogspot.com",
                                                   "3.bp.blogspot.com", "4.bp.blogspot.com"}:
            urls.append(addr)
    if len(urls) != 20:
        raise RuntimeError(f"Expected 20 published images for section {part}")
    return part, {"url": url, "page": receipt, "urls": urls}


def photo(url):
    data, receipt = read(url, 65536, prefix=True)
    with Image.open(BytesIO(data)) as image:
        exif = image.getexif()
        timing = exif.get_ifd(34665)
        gps = exif.get_ifd(34853)
        return {"receipt": receipt, "captured": timing.get(36867),
                "offset": timing.get(36881), "gps_fix_present": all(key in gps for key in (1, 2, 3, 4))}


def analyze_photos(frames, centre):
    original = [frame for frame in frames if frame["captured"]]
    known_offset = [frame for frame in original if frame["offset"]]
    assumed = [datetime.strptime(frame["captured"], "%Y:%m:%d %H:%M:%S")
               for frame in original if not frame["offset"]]
    explicit_gap = [abs((iso(frame["captured"].replace(":", "-", 2).replace(" ", "T")
                             + frame["offset"]) - centre).total_seconds())
                    for frame in known_offset]
    return {"frames": len(frames), "frame_header_bytes": sum(f["receipt"]["bytes"] for f in frames),
            "clock_fields": len(original), "dated_20221025": sum(f["captured"].startswith("2022:10:25")
                                                               for f in original),
            "valid_fixes": sum(f["gps_fix_present"] for f in frames),
            "frames_with_explicit_utc_offset": len(known_offset),
            "explicit_offset_abs_time_gap_s": explicit_gap,
            "closest_unzoned_comparing_as_utc_s": min(abs((t.replace(tzinfo=timezone.utc) - centre)
                                                         .total_seconds()) for t in assumed),
            "closest_unzoned_comparing_as_eest_s": min(abs((t.replace(tzinfo=SITE_LOCAL) - centre)
                                                          .total_seconds()) for t in assumed)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=8) as pool:
        ep = pool.submit(echo)
        pp = pool.submit(port)
        official = list(pool.map(granule, ("G2525061474-ASF", "G2967381592-ASF", "G2967381597-ASF")))
        albums = dict(pool.map(album, PARTS.items()))
        for a in albums.values():
            a["frames"] = list(pool.map(photo, a.pop("urls")))
        ship_page = BLOG + "volendam.html"
        ship, ship_proof = pool.submit(read, ship_page, 262144).result()
    public_ship_text = BeautifulSoup(ship, "html.parser").select_one(".post-body").get_text(" ", strip=True)
    nav = ep.result()
    start, stop = map(iso, official[1]["time_utc"])
    post_time_check = "調快一小時" in public_ship_text
    delta_ms = 1000 * (iso(nav["first_packet_time_utc"]) - start).total_seconds()
    if abs(delta_ms) >= 2 or not all(item["covers_old_port_water_reference"] for item in official):
        raise RuntimeError("Local burst-to-waveform admission failed")
    result = {"official_scenes": official, "native_echo": nav | {"first_packet_delta_official_ms": delta_ms},
              "cruise_planning_call": pp.result(), "traveller_same_trip": {"url": ship_page,
                  "receipt": ship_proof, "mentions_ship_clock_advanced_one_hour": post_time_check},
              "photography_albums": albums, "photography_summary": analyze_photos(
                  [frame for a in albums.values() for frame in a["frames"]], start + (stop - start) / 2),
              "scoreable_ships_added": 0, "scoreable_water_sq_km_added": 0}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

