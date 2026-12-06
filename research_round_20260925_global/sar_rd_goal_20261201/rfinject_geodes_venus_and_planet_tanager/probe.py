"""Bounded public CNES VENµS and Planet Tanager product-metadata screening."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from time import sleep
from urllib.parse import urlsplit

from pyproj import Transformer
import requests
import shapely
from shapely.geometry import shape
from shapely.ops import transform


REGISTRY = Path(__file__).resolve().parent.parent / "sarfish_holdout_honduras_reference" / "probe.py"
CNES = "https://geodes-portal.cnes.fr/api/stac"
PLANET = "https://www.planet.com/data/stac/tanager-core-imagery/catalog.json"
COLLECTIONS = ("THEIA_VENUS_VM5_L1C", "THEIA_REFLECTANCE_VENUS_VM5_L2A")
GATE = timedelta(seconds=180)
PRIMARY = {"E642", "44A7", "5996"}
ID_RE = re.compile(r"\d{8}_\d{6}_\d{2}_\d{4}")
AREA = Transformer.from_crs(4326, 6933, always_xy=True).transform


def request(url, params=None, body=None, limit=70_000):
    for attempt in range(3):
        try:
            with requests.request("POST" if body is not None else "GET", url, params=params, json=body,
                                  auth=lambda req: req, timeout=(7, 17), stream=True,
                                  headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                raw = response.raw.read(limit + 1, decode_content=True)
                if len(raw) > limit:
                    raise ValueError("public catalogue response exceeded bounded read")
                return json.loads(raw), dict(http=response.status_code, bytes=len(raw), sha256=sha256(raw).hexdigest())
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
            sleep(1 + attempt)


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def iso(time):
    return time.isoformat().replace("+00:00", "Z")


def area(geom):
    return round(transform(AREA, geom).area / 1e6, 6)


def cnes_index(bounds, start, end):
    payload = {"page": 1, "limit": 20, "bbox": list(bounds), "query": {
        "dataset": {"in": list(COLLECTIONS)}, "start_datetime": {"lte": iso(end)},
        "end_datetime": {"gte": iso(start)}
    }}
    doc, receipt = request(CNES + "/items", body=payload)
    data = doc["features"]
    context = doc["context"]
    if context["matched"] != len(data) or context["returned"] != len(data):
        raise ValueError("incomplete CNES features")
    if any(x["collection"] not in COLLECTIONS for x in data):
        raise ValueError("unexpected CNES collection")
    return data, receipt


def cnes_control():
    known = "URN:FEATURE:DATA:gdh:0b1b7943-3ee9-3ff0-a08a-56b06a2affa8:V1"
    item, sample_receipt = request(CNES + f"/collections/{COLLECTIONS[1]}/items/{known}")
    p = item["properties"]
    moment = utc(p["start_datetime"])
    width = timedelta(seconds=2)
    bounds = (-68.4, -16.5, -67.9, -16.1)
    hits, joint_receipt = cnes_index(bounds, moment - width, moment + width)
    fixed, wrong_area = cnes_index((10., 44., 12., 45.), moment - width, moment + width)
    other, early_time = cnes_index(bounds, utc("1990-01-01T00:00:00Z"), utc("1990-01-01T00:00:10Z"))
    if item["id"] != known or known not in {f["id"] for f in hits} or fixed or other:
        raise ValueError("CNES control failed")
    return dict(known=known, acquisition_start=p["start_datetime"], different_metadata_datetime=p["datetime"],
                positive_hits=len(hits), impossible_historical_hits=len(other), unrelated_area_hits=len(fixed),
                sample_receipt=sample_receipt, joined_receipt=joint_receipt,
                early_time_receipt=early_time, wrong_area_receipt=wrong_area)


def cnes_parent(scene, kind):
    name, parent, water, first, last = scene
    if kind == "pad":
        start, end = first - GATE, last + GATE
    elif kind == "day":
        start, end = first.replace(hour=0, minute=0, second=0), first.replace(hour=23, minute=59, second=59, microsecond=999999)
    else:
        start, end = first, last
    items, receipt = cnes_index(parent.bounds, start, end)
    hits = []
    for item in items:
        p = item["properties"]
        begin, stop = utc(p["start_datetime"]), utc(p["end_datetime"])
        if not (begin <= end and stop >= start):
            raise ValueError("CNES result ignores requested acquisition interval")
        geom = shapely.make_valid(shape(item["geometry"]))
        hits.append(dict(id=item["id"], first_utc=iso(begin), last_utc=iso(stop),
                         parent_overlap_km2=area(geom.intersection(parent)),
                         water_overlap_km2=area(geom.intersection(water))))
    return f"{kind}|{name}", dict(first_utc=iso(start), last_utc=iso(end), bbox=list(parent.bounds),
                                   hit_count=len(hits), features=hits, receipt=receipt)


def planet_items(scenes):
    root, root_receipt = request(PLANET, limit=430_000)
    children = [x["href"] for x in root["links"] if x["rel"] == "child"]
    with ThreadPoolExecutor(4) as pool:
        collections = list(pool.map(lambda u: request(u, limit=430_000), children))
    archive, manifests = {}, {}
    for doc, receipt in collections:
        links = [x["href"] for x in doc["links"] if x["rel"] == "item"]
        if any(x["rel"] in {"next", "items", "child"} for x in doc["links"]):
            raise ValueError("static collection inventory is incomplete")
        manifest = []
        for link in links:
            path = urlsplit(link)
            item = path.path.rsplit("/", 1)[1].removesuffix(".json")
            if path.netloc != "www.planet.com" or not ID_RE.fullmatch(item):
                raise ValueError("unexpected Tanager scene identifier")
            archive.setdefault(item, link)
            manifest.append(item)
        manifests[doc["id"]] = dict(count=len(manifest), ids=sorted(manifest), receipt=receipt)
    candidates, matches = [], []
    for item, link in sorted(archive.items()):
        lead = datetime.strptime(item[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        for scene in scenes:
            _, _, _, first, last = scene
            if lead.date() == first.date():
                candidates.append((item, link, scene))
            if lead <= last + GATE and lead + timedelta(seconds=1) >= first - GATE:
                matches.append((item, link, scene))
    all_verification = {item: link for item, link, _ in candidates + matches}
    def get_item(pair):
        item, uri = pair
        doc, receipt = request(uri, limit=1_200_000)
        p = doc["properties"]
        moment = utc(p["datetime"])
        expected_centiseconds = datetime.strptime(item[:18], "%Y%m%d_%H%M%S_%f").replace(tzinfo=timezone.utc)
        if doc["id"] != item or abs((moment - expected_centiseconds).total_seconds()) > .011:
            raise ValueError("Tanager key time control failed")
        geom = shapely.make_valid(shape(doc["geometry"]))
        return item, (geom, moment, dict(utc=iso(moment), gsd_m=p.get("gsd"), bbox=doc["bbox"], receipt=receipt))
    with ThreadPoolExecutor(5) as pool:
        verified = dict(pool.map(get_item, all_verification.items()))
    rows = []
    for item, _, scene in candidates + [pair for pair in matches if pair not in candidates]:
        name, parent, water, first, last = scene
        geom, moment, _ = verified[item]
        rows.append(dict(product=name, planet_item=item,
                         inside_180s=first - GATE <= moment <= last + GATE,
                         parent_overlap_km2=area(parent.intersection(geom)),
                         water_overlap_km2=area(water.intersection(geom)),
                         seconds_from_raw=max(0., (moment - last).total_seconds(), (first - moment).total_seconds())))
    return dict(root_receipt=root_receipt, subcollections=manifests, products=len(archive),
                row_count=len(rows), unique_checked_item_count=len(verified), exact_time_overlap_before_geometry=len(matches),
                item_details={key: fields for key, (_, _, fields) in verified.items()}, same_day_join=rows)


def run(cache):
    basis = runpy.run_path(str(REGISTRY))
    registry = basis["registry"](cache)
    ocean, = json.loads((cache / "ocean.json").read_bytes())["features"]
    sea = shapely.make_valid(shapely.make_valid(shape(ocean["geometry"])).simplify(.025, preserve_topology=True))
    scenes = []
    for name, parent in sorted(registry.items()):
        _, begin, end = basis["parse"](name)
        scenes.append((name, parent, parent.intersection(sea), basis["utc"](begin), basis["utc"](end)))
    jobs = [(scene, "pad") for scene in scenes]
    jobs += [(scene, scope) for scene in scenes if scene[0][-4:] in PRIMARY for scope in ("strict", "day")]
    def read_case(x):
        return cnes_parent(*x)
    with ThreadPoolExecutor(10) as pool:
        control = pool.submit(cnes_control)
        planet = pool.submit(planet_items, scenes)
        cnes = dict(pool.map(read_case, jobs))
        controls, planet = control.result(), planet.result()
    return dict(cnes_controls=controls, cnes_cases=cnes, planet=planet, rf_parent_count=len(scenes),
                subject_footprints=list(sorted(PRIMARY)), formal_score=False, independent_water_km2=0,
                original_pixels_read=0, native_radar_bytes=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(json.dumps(dict(cnes_queries=len(result["cnes_cases"]), cnes_hits=sum(x["hit_count"] for x in result["cnes_cases"].values()),
                          planet_items=result["planet"]["products"], planet_same_day_pairs=result["planet"]["row_count"],
                          planet_time_candidates=result["planet"]["exact_time_overlap_before_geometry"])), flush=True)


if __name__ == "__main__":
    main()