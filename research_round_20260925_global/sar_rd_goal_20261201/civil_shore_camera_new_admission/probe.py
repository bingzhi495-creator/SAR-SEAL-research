"""Bounded independent civil camera / Sentinel-1 IW metadata admission."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from pyproj import CRS, Transformer
import requests
from shapely.geometry import Point, Polygon
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError

PARENT = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7"
JARO = (16 + 32/60 + 28/3600, 54 + 32/60 + 33/3600)
CAM = "https://www.worldcam.pl/kamery/polska/jaroslawiec/8783-plaza"
MUNI = "https://postomino.pl/cms/708/kamery-online"
LIVE = "https://jaroslawiec-plaza.webcamera.pl/"
SEASIDE = "https://www.vision-environnement.com/en/webcam/poland/pomeranie-occidentale/737-jaroslawiec/"
INDEX = "https://jaroslawiec.com/kamery.php"
GALLERY = "https://jaroslawiec-plaza.webcamera.pl/zdjecia-z-kamery"
PLAYER = "https://www.vision-environnement.com/live/player/jaroslawiec0.php"
CDX = "https://web.archive.org/cdx/search/cdx"
AVAILABLE = "https://archive.org/wayback/available"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
BASE = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr/"
FIG = "https://api.figshare.com/v2/articles/28814993"
SITES = {
    "Currituck": (-75.826, 36.378), "Jennette": (-75.597, 35.912),
    "Oak": (-78.224, 33.913), "Horace": (-97.053, 27.828),
    "TMMC": (-122.974, 37.994), "Huangcuo": (118.168, 24.454),
    "Xishawan": (118.920, 24.883),
}


def read(url, limit, query=None, stop_after=None):
    proof = {"url": url, "query": query, "limit": limit}
    try:
        with requests.get(url, params=query, auth=lambda x: x, timeout=(6, 12), stream=True,
                          headers={"Accept-Encoding": "identity"}) as response:
            size = stop_after or (limit+1 if response.ok else min(1024, limit))
            body = response.raw.read(size, decode_content=True)
            proof.update(http=response.status_code, bytes=len(body),
                         sha256=sha256(body).hexdigest(),
                         mime=response.headers.get("Content-Type"), final_host=urlsplit(response.url).hostname,
                         prefix_only=bool(stop_after))
            if len(body) > limit:
                raise ValueError("Public metadata response exceeds bound")
            return body, proof
    except (OSError, HTTPError, requests.RequestException, ValueError) as exc:
        proof["error_class"] = type(exc).__name__
        return b"", proof


def json_read(job):
    key, url, limit, *query = job
    for _ in range(3):
        body, receipt = read(url, limit, next(iter(query), None))
        if receipt.get("http") not in (None, 502, 503, 504):
            break
    if receipt.get("http") != 200 or not body:
        return key, receipt, None
    try:
        result = json.loads(body)
    except ValueError:
        return key, receipt, None
    return key, receipt, result


def polygon(item):
    rings = []
    for group in item["polygons"]:
        for entry in group:
            ll = [float(x) for x in entry.split()]
            rings.append(Polygon(zip(ll[1::2], ll[::2])))
    return unary_union(rings)


def support(poly, coordinate, limit_m=5_000):
    lon, lat = coordinate
    # Avoid a projected long edge in remote polygons. A 5-km buffer is entirely
    # inside a 0.5-degree bounding box for every station used in this screen.
    if not poly.envelope.intersects(Point(lon, lat).buffer(.5).envelope):
        return False
    local = CRS.from_proj4(f"+proj=aeqd +ellps=WGS84 +lon_0={lon} +lat_0={lat}")
    project = Transformer.from_crs(4326, local, always_xy=True).transform
    return transform(project, poly).distance(Point(0,0)) <= limit_m


def cameras():
    sources = (CAM, MUNI, LIVE, SEASIDE, INDEX, GALLERY, PLAYER)
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        jobs = [pool.submit(read, url, 500_000) for url in sources]
        pages = [job.result() for job in jobs]
    urls = set()
    public_pages = {}
    for url, (body, receipt) in zip(sources, pages):
        row = {"response": receipt}
        if receipt.get("http") == 200 and body:
            soup = BeautifulSoup(body, "html.parser")
            if url == CAM:
                date_pattern = r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}$"
                today = sorted({im.get("alt") for im in soup.select("img[alt]")
                                if re.fullmatch(date_pattern, im.get("alt"))})
                row.update(displayed_archive_dates=today,
                           same_date_link="2024-10-26" in today,
                           archive_heading=any("Archiwum" in t.get_text() for t in soup.select("h2, h3")))
            if url in (SEASIDE,GALLERY,PLAYER):
                forms = [f for f in soup.select("form") if f.select("input[type=date]")]
                row["date_form_provider_hosts"] = [urlsplit(f.get("action","")).hostname for f in forms]
                row["historical_exposure_date_text"] = "2024-10-26" in soup.get_text()
                row["live_stream_player"] = any("/live_stream?" in str(x.get("src")) for x in soup.select("iframe[src]"))
            for a in soup.select("a[href], iframe[src], video[src], source[src]"):
                link = next(iter(filter(None, (a.get("href"), a.get("src")))), "")
                host = urlsplit(link).hostname or ""
                if ("jaroslaw" in host or "jaroslaw" in link.lower()) and (host.endswith(".webcamera.pl") or host=="imageserver.webcamera.pl"):
                    urls.add("https://"+host+(urlsplit(link).path or "/"))
        public_pages[url] = row
    return public_pages, sorted(urls)


def archive(url, time_stamp):
    queries = [
        ("same_day", CDX, 16_000, {"url": url, "from": "20241026", "to": "20241026",
                                  "output": "json", "fl": "timestamp,mimetype,statuscode", "limit": 25}),
        ("nearest", AVAILABLE, 16_000, {"url": url, "timestamp": time_stamp}),
    ]
    response = {}
    for key, address, cap, query in queries:
        _, proof, obj = json_read((key,address,cap,query))
        hit = None
        if obj is not None:
            if key == "same_day":
                if not isinstance(obj, list) or len(obj)>=26 or (obj and obj[0] != ["timestamp","mimetype","statuscode"]):
                    raise ValueError("Partial or unexpected CDX response")
                hit = obj[1:]
            else:
                row = obj.get("archived_snapshots",{}).get("closest")
                if row and row.get("available"):
                    when = datetime.strptime(row["timestamp"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    base = datetime.strptime(time_stamp,"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    hit = {"timestamp": row["timestamp"], "offset_seconds": (when-base).total_seconds(),
                           "status": row["status"]}
        response[key] = {"receipt": proof, "hit":hit}
    return response


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("catalogue", type=Path)
    arg.add_argument("output", type=Path)
    opts = arg.parse_args()
    prior = runpy.run_path(str(opts.root/"sarfish_holdout_honduras_reference"/"probe.py"))
    registry = prior["registry"](opts.catalogue)
    campaigns = {name: [p for p, shape in registry.items() if support(shape, loc)] for name, loc in SITES.items()}
    parent_hits = [p for p, pgeom in registry.items() if support(pgeom,JARO)]
    exact_parents = [p for p in parent_hits if p.removesuffix(".SAFE")==PARENT]
    point = Point(JARO)
    if len(exact_parents) != 1 or not registry[exact_parents[0]].covers(point):
        raise ValueError("Expected exact 44A7 parent at camera coordinate")
    q = {"collection_concept_id": "C2709161906-ASF", "temporal": "2024-10-26T05:08:25Z,2024-10-26T05:09:25Z",
         "bounding_box": "16.46,54.47,16.63,54.62", "granule_ur": "S1*VV*BURST",
         "options[granule_ur][pattern]": "true", "page_size": 100}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(json_read, job) for job in [
            ("bursts", CMR, 200_000, q), ("dataset", FIG, 145_000),
            ("group18_echo", BASE+"burst_18/echo/zarr.json", 6_000),
        ]]
        cams = pool.submit(cameras)
        metadata = {key: (proof, obj) for key,proof,obj in (job.result() for job in jobs)}
        pages, discovered = cams.result()
    cmr_rows = metadata["bursts"][1]["feed"]["entry"]
    if len(cmr_rows)>=100:
        raise ValueError("CMR page was capped")
    looks = []
    for row in cmr_rows:
        if not any("_056269_06E3F0_" in l.get("href","") for l in row.get("links",[])):
            continue
        geom = polygon(row)
        if support(geom,JARO):
            looks.append({"cmr_id":row["id"], "title":row["title"],
                          "utc":[row["time_start"],row["time_end"]], "covers_camera_point":geom.covers(point)})
    looks.sort(key=lambda x:x["utc"][0])
    chosen = [row for row in looks if row["covers_camera_point"]]
    anchor = "20241026050900"
    if chosen:
        start = datetime.fromisoformat(chosen[0]["utc"][0].replace("Z","+00:00"))
        anchor = start.strftime("%Y%m%d%H%M%S")
    urls = sorted({CAM, MUNI, LIVE, SEASIDE, GALLERY, PLAYER, *discovered})
    if len(urls)>14:
        raise ValueError("Archive URL set exceeds predeclared bound")
    with ThreadPoolExecutor(max_workers=10) as pool:
        tasks = {url:pool.submit(archive,url,anchor) for url in urls}
        archive_results = {url:task.result() for url,task in tasks.items()}
    packet_src = str(opts.root/"denmark_october_iw2_refcheck"/"receipt.json")
    stored = json.loads(Path(packet_src).read_bytes())
    packet, = [row for row in stored["groups"] if row["group"]==18]
    look, = chosen
    if packet["cmr_id"]!=look["cmr_id"] or packet["burst_id"]!=look["title"]:
        raise ValueError("Group 18 has inconsistent burst identity")
    echo = metadata["group18_echo"][1]
    if (echo["data_type"],echo["shape"]) != ("complex64",packet["array_shape"]):
        raise ValueError("Group 18 metadata and previous packet receipt disagree")
    dataset = metadata["dataset"][1]
    result = {
        "scope": "Civil shore-camera catalogue and archive admission only. No photos, waveform, or detector scoring.",
        "campaign": {"source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12575733/", "figshare":metadata["dataset"][0],
                     "figshare_title":dataset.get("title") if dataset else None,
                     "publisher_metadata_objects":len(dataset.get("files",[])) if dataset else None,
                     "station_parent_pairs_within_5km":campaigns, "parent_products":len(registry)},
        "jaroslawiec": {
            "approx_reference_coordinate_source":CAM,
            "parent_intersections_within_5km":parent_hits,
            "nominal_parent_covers_public_camera_station":True,
            "group18_echo_metadata":metadata["group18_echo"][0],
            "group18_shape":echo["shape"], "group18_type":echo["data_type"],
            "packet_receipt":"../denmark_october_iw2_refcheck/receipt.json",
            "group18_first_packet_utc":packet["first_raw_packet_utc"],
            "group18_first_packet_offset_ms":packet["absolute_offset_ms"],



            "station_water_cells_and_camera_field_of_view_unverified":True,
            "burst_catalogue":metadata["bursts"][0], "cmr_rows_before_datatake_filter":len(cmr_rows),
            "matching_nominal_bursts_within_5km":looks,
            "research_anchor_UTC":anchor,
            "public_pages":pages, "discovered_sources_count":len(discovered), "archives":archive_results,
        },
        "admitted_complete_positive_windows":0, "admitted_complete_empty_water_windows":0,
        "exposure_confirmed_frames":0, "echo_samples_decoded":0,
    }
    opts.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
