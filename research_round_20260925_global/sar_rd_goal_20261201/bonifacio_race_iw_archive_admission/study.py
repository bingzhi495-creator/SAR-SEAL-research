
"""Resolve documented Bonifacio civil race examples to the official IW radar catalogue."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup
import requests
from shapely.geometry import Point, box, shape


GALLERY = "https://dataspace.copernicus.eu/gallery/2025-4-1-following-ocean-race-sentinel-1"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
SHORT = "https://link.dataspace.copernicus.eu/"
AREA = (8.7, 40.75, 10.05, 41.48)
SHIPS = ("e8dr", "sosd", "hdxx")
SCENE = "agvp"
BEGIN = "2025-09-01T00:00:00Z"
END = "2025-09-02T00:00:00Z"


def get(url, limit, *, params=None, headers=None, redirects=True):
    with requests.get(url, params=params, headers=headers, allow_redirects=redirects,
                      stream=True, timeout=(5, 15), auth=lambda req: req) as response:
        length = limit + 1
        if headers and "Range" in headers and response.status_code != 401:
            length = limit
        body = response.raw.read(length, decode_content=True)
        if len(body) > limit:
            raise ValueError("Public request exceeded byte cap")
        return body, dict(url=url, status=response.status_code, bytes=len(body),
                          sha256=sha256(body).hexdigest(),
                          content_range=response.headers.get("Content-Range")), response.headers.get("Location")


def shortcut(key):
    _, proof, redirect = get(SHORT + key, 2048, redirects=False)
    url = urlsplit(redirect)
    if proof["status"] != 301 or url.netloc != "browser.dataspace.copernicus.eu":
        raise ValueError("Gallery navigation target changed")
    q = {k: v[0] for k, v in parse_qs(url.query).items()}
    clock = {k: q.get(k) for k in ("datasetId", "fromTime", "toTime", "mosaickingOrder", "dateMode")}
    if clock["fromTime"] != "2025-09-01T01:00:00.000Z" or clock["toTime"] != "2025-09-01T23:59:59.999Z":
        raise ValueError("Gallery time interval changed")
    return key, (proof | clock, Point(float(q["lng"]), float(q["lat"])))


def official(mode):
    a, b, c, d = AREA
    wkt = f"POLYGON(({a} {b},{c} {b},{c} {d},{a} {d},{a} {b}))"
    query = " and ".join((
        "Collection/Name eq 'SENTINEL-1'", f"contains(Name,'_IW_{mode}')",
        f"ContentDate/Start ge {BEGIN}", f"ContentDate/Start lt {END}",
        f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')",
    ))
    body, proof, _ = get(CDSE, 24_000, params={"$filter": query, "$count": "true",
                                               "$top": "30", "$select": "Name,Id,ContentDate,GeoFootprint"})
    data = json.loads(body)
    if proof["status"] != 200 or data.get("@odata.nextLink") or len(data["value"]) != data["@odata.count"]:
        raise ValueError("Catalogue did not completely return the bounded date")
    return mode, (data["value"], proof)


def download_probe(spec):
    category, uuid, venue, action = spec
    url = f"https://{venue}.dataspace.copernicus.eu/odata/v1/Products({uuid})/{action}"
    body, proof, _ = get(url, 256, headers={"Range": "bytes=0-255"}, redirects=False)
    if proof["status"] != 401 or proof["content_range"] is not None:
        raise ValueError("Public byte-range status changed")
    result = json.loads(body)
    return category, proof | {"returned_error_code": result["code"],
                              "raw_signal_bytes_received": 0}


def run(cache):
    library = runpy.run_path(str(Path(__file__).resolve().parent.parent
                                / "sarfish_holdout_honduras_reference/probe.py"))
    registry = library["registry"](cache)
    with ThreadPoolExecutor(6) as pool:
        page = pool.submit(get, GALLERY, 145_000)
        links = dict(pool.map(shortcut, (SCENE, *SHIPS)))
        published = dict(pool.map(official, ("RAW", "GRD")))
        gallery, gallery_proof, _ = page.result()
        raw, _ = published["RAW"]
        probes = list(pool.map(download_probe, [
            (item["Name"], item["Id"], venue, action) for item in raw for venue, action in
            [("download", "$value"), ("zipper", "$value"), ("zipper", "$zip")]]))
    anchors = BeautifulSoup(gallery, "html.parser").find_all("a", href=True)
    targets = set()
    for anchor in anchors:
        url = anchor["href"]
        if "safelinks.protection.outlook.com" in url:
            url = parse_qs(urlsplit(url).query).get("url", [url])[0]
        if url.startswith(SHORT):
            targets.add(url[len(SHORT):])
    if not {SCENE, *SHIPS} <= targets:
        raise ValueError("Recorded scene and yacht short links are absent from the official gallery")
    rows = []
    for item in raw:
        radar_key = library["parse"](item["Name"])[0]
        geom = shape(item["GeoFootprint"])
        candidates = sorted(x["Name"] for x in published["GRD"][0] if library["parse"](x["Name"])[0] == radar_key)
        if not geom.is_valid or len(candidates) != 2:
            raise ValueError("Bad geometry or product linkage in official catalogue")
        rows.append(dict(name=item["Name"], id=item["Id"], utc=item["ContentDate"],
                         linked_product_variants=candidates,
                         gallery_boat_plot_centres_inside_nominal_raw_footprint=sum(
                             geom.covers(links[k][1]) for k in SHIPS)))
    names = [item["Name"].removesuffix(".SAFE") for item in raw]
    return dict(gallery=gallery_proof, docs_links={k: v[0] for k, v in links.items()},
                regional_bounds=AREA, official_catalogue_proofs={k: v[1] for k, v in published.items()},
                official_raw_grd_rows={k: len(v[0]) for k, v in published.items()},
                official_raw=sorted(rows, key=lambda r: r["utc"]["Start"]),
                download_probes=[{"raw": k, **v} for k, v in probes],
                existing_rfinject_registry_size=len(registry), matching_readable_rfinject=[k for k in names if k in registry],
                whole_water_truth_admitted=False, new_independent_scoring_ship_instances=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_public_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.ordinary_public_catalogue_cache)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("official_raw_grd_rows", "official_raw",
                                                   "matching_readable_rfinject")}))

