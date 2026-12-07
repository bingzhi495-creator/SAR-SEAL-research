"""Verify Hunte public second-clock vessel passages against actual Level-0 catalogue intervals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlparse
from xml.etree import ElementTree as ET

import requests


HERE = Path(__file__).resolve().parent
INVENTORY = HERE.parent / "rfinject_full_optical_catalogue_join" / "earth_search.json"
ARTICLE = "https://www.mdpi.com/2077-1312/14/20/1879"
TABLE = "https://mdpi-res.com/d_attachment/jmse/jmse-14-01879/article_deploy/jmse-14-01879.xml"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
NBS = "https://nbstds.met.no/thredds/fileServer/nbsArchive/"
TEMPORAL = "2026-06-24T00:00:00Z,2026-07-18T00:00:00Z"


def fetch(url, limit, params=None, span=None):
    headers = {"Accept-Encoding": "identity"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    for proxied in (True, False, True):
        try:
            with requests.Session() as session:
                session.trust_env = proxied
                session.auth = lambda req: req
                with session.get(url, params=params, headers=headers, timeout=(4, 12), stream=True) as response:
                    expected = 206 if span else 200
                    if response.status_code != expected:
                        continue
                    content_range = response.headers.get("Content-Range")
                    if span and not re.fullmatch(rf"bytes {span[0]}-{span[1]}/\d+", content_range or ""):
                        raise ValueError("Wrong official object byte interval")
                    raw = response.raw.read(limit + 1, decode_content=True)
                    if len(raw) > limit or (span and len(raw) != span[1] - span[0] + 1):
                        raise ValueError("Public response exceeded byte budget or was incomplete")
                    return raw, {
                        "source": url, "http": response.status_code, "bytes": len(raw),
                        "sha256": sha256(raw).hexdigest(), "content_range": content_range,
                        "response_date": response.headers.get("Date"),
                        "cmr_hits": response.headers.get("CMR-Hits"),
                    }
        except requests.RequestException:
            continue
    raise RuntimeError(f"Public request unavailable {url}")


def as_utc(label):
    return datetime.fromisoformat(label.replace("Z", "+00:00")).replace(tzinfo=timezone.utc)


def lidar():
    data, receipt = fetch(TABLE, 300_000)
    table = ET.fromstring(data).find(".//table-wrap[@id='jmse-14-01879-t0A4']")
    if table is None:
        raise ValueError("Published optical ranging comparison table missing")
    passages = []
    for row in table.findall(".//tbody/tr"):
        fields = ["".join(element.itertext()).strip() for element in row.findall("td")]
        if len(fields) != 8:
            raise ValueError("Published passage row has a new schema")
        dt = datetime.strptime(f"{fields[0]} {fields[1]}", "%d %B %Y %H:%M:%S").replace(
            tzinfo=timezone.utc
        )
        # Never save individual positions or ship IDs. The fitted points only establish
        # a region for this catalogue query and a conservative parent-box prefilter.
        passages.append((dt, float(fields[6]), float(fields[5])))
    if len(passages) != 71:
        raise ValueError("Expected all 71 evaluated passages")
    return passages, receipt


def scene_query(passages, mode):
    center = tuple(sum(p[index] for p in passages) / len(passages) for index in (1, 2))
    params = {"provider": "ASF", "point": ",".join(f"{x:.7f}" for x in center), "page_size": 200,
              "granule_ur": f"S1*_{mode}_RAW_*-RAW",
              "options[granule_ur][pattern]": "true", "temporal": TEMPORAL}
    raw, receipt = fetch(CMR, 200_000, params)
    entries = [item for item in json.loads(raw)["feed"]["entry"] if item["title"].endswith("-RAW")]
    if len(entries) != int(receipt["cmr_hits"]):
        raise ValueError("ASF catalogue was paginated or contains unexpected product type")
    return entries, receipt


def scene_bounds(items):
    return [
        (row["title"], as_utc(row["time_start"]), as_utc(row["time_end"]))
        for row in items
    ]


def distance(timestamp, start, end):
    if timestamp < start:
        return (start - timestamp).total_seconds()
    if timestamp > end:
        return (timestamp - end).total_seconds()
    return 0.0


def raw_prefix(item):
    product, start, _ = item
    uri = f"{NBS}{product[:3]}/{start:%Y/%m/%d}/IW/{product.removesuffix('-RAW')}.zip"
    b, receipt = fetch(uri, 64, span=(0, 63))
    if not b.startswith(b"PK\x03\x04"):
        raise ValueError("Official byte range is not a ZIP local header")
    return receipt | {"product": product, "zip_signature": True}


def ordinary_prefilter(passages):
    raw = INVENTORY.read_bytes()
    inv = json.loads(raw)
    if inv["failures"] or len(inv["queries"]) != 145:
        raise ValueError("Expected the existing 145-parent public inventory")
    geography = set()
    joint = set()
    for row in inv["queries"]:
        label = row["source"]
        bbox = parse_qs(urlparse(row["receipt"]["url"]).query)["bbox"][0]
        w, s, e, n = map(float, bbox.split(","))
        fields = re.search(r"_(\d{8}T\d{6})_(\d{8}T\d{6})_", label).groups()
        a, b = [
            datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            for value in fields
        ]
        for stamp, lon, lat in passages:
            if w <= lon <= e and s <= lat <= n:
                geography.add(label)
                if distance(stamp, a, b) <= 900:
                    joint.add(label)
    return {"parents": 145, "matching_nominal_bounding_box_products": len(geography),
            "matching_bounds_and_time_padded_900s_products": len(joint),
            "existing_ordinary_inventory_sha256": sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    passages, article = lidar()
    with ThreadPoolExecutor(max_workers=3) as pool:
        fetched = {mode: pool.submit(scene_query, passages, mode) for mode in ("IW", "EW", "SM")}
        per_mode = {mode: result.result() for mode, result in fetched.items()}
    items = scene_bounds(per_mode["IW"][0])
    ranked = sorted(
        (distance(t, start, end), t, name, start, end)
        for t, _, _ in passages for name, start, end in items
    )
    spacing = {
        str(cut): {
            "passage_product_pairs": sum(gap <= cut for gap, *_ in ranked),
            "distinct_passages": len({t for gap, t, *_ in ranked if gap <= cut}),
            "distinct_products": len({name for gap, _, name, *_ in ranked if gap <= cut}),
        }
        for cut in (0, 30, 180, 900)
    }
    delta, time, _, start, _ = ranked[0]
    siblings = [
        item for item in items if item[1].date() == start.date()
        and abs((item[1] - start).total_seconds()) < 32
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        transport = list(pool.map(raw_prefix, siblings))
    report = {
        "article": ARTICLE, "xml_table_receipt": article,
        "independent_lidar_fitted_passages": len(passages),
        "distinct_utc_days": len({t.date() for t, _, _ in passages}),
        "catalog_receipts": {mode: receipt | {"science_products": len(rows)}
                             for mode, (rows, receipt) in per_mode.items()},
        "iw_parent_windows": [
            {"product": name, "utc": [start.isoformat(), stop.isoformat()]}
            for name, start, stop in items
        ],
        "windows_padded_s": spacing,
        "nearest_passage_utc": time.isoformat(),
        "nearest_gap_s": round(delta, 3),
        "nearest_public_zip_prefix": transport,
        "known_public_roster": ordinary_prefilter(passages),
        "independent_same_time_vessels": 0,
        "official_scored_area_km2": 0,
        "radar_science_echo_bytes": 0,
    }
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
