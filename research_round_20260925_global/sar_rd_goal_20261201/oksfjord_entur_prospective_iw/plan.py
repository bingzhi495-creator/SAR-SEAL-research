"""Reproduce a bounded join of ESA planned coastal IW and issued public CDSE metadata."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from sys import argv
from xml.etree import ElementTree as ET

import requests
from shapely.geometry import Point, Polygon, box, shape

from probe import BOX, CAT, POINTS, fetch

PLAN = "https://sentinels.copernicus.eu/documents/d/sentinel/"
KMLS = ("s1c_mp_user_20261204t174625_20261226t201300",
        "s1d_mp_user_20261204t180029_20261224t194200")
START = "2026-12-07T00:00:00"
STOP = "2026-12-13T00:00:00"


def plans(suffix):
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(PLAN + suffix, timeout=(6, 20), stream=True) as response:
            response.raise_for_status()
            data = response.raw.read(5_000_001, decode_content=True)
            assert len(data) <= 5_000_000
            meta = {"url": response.url, "status": response.status_code,
                    "body_bytes": len(data), "sha256": sha256(data).hexdigest()}
    territory = box(*map(float, BOX.split(",")))
    selected = []
    for item in ET.fromstring(data).findall(".//{*}Placemark"):
        rec = {n.attrib["name"]: n.findtext("{*}value")
               for n in item.findall("./{*}ExtendedData/{*}Data")}
        if rec.get("Mode") != "IW":
            continue
        start, end = (rec[k] for k in ("ObservationTimeStart", "ObservationTimeStop"))
        if end <= START or start >= STOP:
            continue
        names = set()
        for nodes in item.findall(".//{*}coordinates"):
            coords = [tuple(map(float, pair.split(",")[:2])) for pair in nodes.text.split()]
            poly = Polygon(coords)
            if poly.is_valid and poly.intersects(territory):
                names.update(k for k, point in POINTS.items() if poly.covers(Point(point)))
        if names:
            selected.append({"platform": rec["SatelliteId"], "orbit": int(rec["OrbitAbsolute"]),
                             "datatake": rec["DatatakeId"].zfill(6),
                             "polarization": rec["Polarisation"], "planned_start": start + "Z",
                             "planned_end": end + "Z", "covered_terminal_proxies": sorted(names)})
    return meta | {"matches": selected}


def issued(rec):
    platform, orbit, take = (rec[k] for k in ("platform", "orbit", "datatake"))
    p = {"$filter": "Collection/Name eq 'SENTINEL-1' and "
         f"startswith(Name,'{platform}_IW_RAW') and contains(Name,'_{orbit:06d}_{take}_') "
         f"and ContentDate/Start ge {START}Z and ContentDate/Start lt {STOP}Z",
         "$orderby": "ContentDate/Start asc", "$top": 100,
         "$select": "Id,Name,ContentDate,GeoFootprint,Online"}
    meta, doc, _ = fetch(CAT, params=p)
    assert doc is not None and not doc.get("@odata.nextLink")
    matches = []
    for row in doc["value"]:
        geo = shape(row.pop("GeoFootprint"))
        names = [k for k, pt in POINTS.items() if geo.covers(Point(pt))]
        if names:
            matches.append(row | {"terminal_proxies_inside": sorted(names)})
    return {"plan": rec, "catalogue": meta, "datatake_rows_total": len(doc["value"]),
            "issued_local_matches": matches}


def run():
    with ThreadPoolExecutor(max_workers=7) as pool:
        plan_reads = list(pool.map(plans, KMLS))
        segments = sorted((row for read in plan_reads for row in read["matches"]),
                          key=lambda row: row["planned_start"])
        unique = list({(r["platform"], r["orbit"], r["datatake"]): r for r in segments}.values())
        verified = list(pool.map(issued, unique))
    return {"public_plan_reads": plan_reads, "issued_local_checks": verified,
            "new_science_bytes": 0, "new_independent_truth_area_km2": 0}


if __name__ == "__main__":
    Path(argv[1]).write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
