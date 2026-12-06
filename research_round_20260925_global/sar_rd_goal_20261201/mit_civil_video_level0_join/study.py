"""Join timestamped MIT Sea Grant acquisitions to public Sentinel-1 IW catalogue metadata."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

import requests
from bs4 import BeautifulSoup
from shapely.geometry import box


HERE = Path(__file__).resolve().parent
MIT = "https://seagrant.mit.edu/auvlab-datasets-marine-perception-2-3/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
BOSTON = (-71.15, 42.23, -70.78, 42.44)
TOLERANCE = 180
CAP_BYTES = 1_000_000
SECONDS = re.compile(r"epoch\s+(\d{10})\s+to\s+(\d{10})", re.IGNORECASE)
PATTERN = re.compile(r"_IW_RAW__0S[^_]+_(\d{8}T\d{6})_(\d{8}T\d{6})_")


def parse_clips(text):
    pairs = sorted(set((int(a), int(b)) for a, b in SECONDS.findall(text)))
    if not pairs or any(a >= b or b-a > 1800 for a,b in pairs):
        raise ValueError("Absent or malformed camera clocks")
    return pairs


def overlaps(a, b):
    return max(0, a[0] - b[1], b[0] - a[1])


def stamped(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec="seconds")


def body(url, params=None):
    with requests.get(url, params=params, stream=True, auth=lambda r:r,
                      headers={"Accept-Encoding":"identity"}, timeout=(8, 20)) as r:
        r.raise_for_status()
        content = r.raw.read(CAP_BYTES + 1, decode_content=True)
        if len(content) > CAP_BYTES:
            raise ValueError("Bounded official metadata response exceeded 1 MB")
        return content, {"sha256":sha256(content).hexdigest(), "bytes":len(content), "http":r.status_code}


def official(day):
    first = day - timedelta(seconds=TOLERANCE)
    last = day + timedelta(days=1, seconds=TOLERANCE)
    fmt = lambda d: d.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    a,b,c,d = BOSTON
    wkt = f"POLYGON(({a} {b},{c} {b},{c} {d},{a} {d},{a} {b}))"
    filter_value = " and ".join((
        "Collection/Name eq 'SENTINEL-1'", "contains(Name,'_IW_RAW')",
        f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')",
        f"ContentDate/Start ge {fmt(first)}", f"ContentDate/Start lt {fmt(last)}",
    ))
    data, metadata = body(CDSE, {"$filter":filter_value, "$count":"true", "$top":100,
                                 "$select":"Name,ContentDate", "$orderby":"ContentDate/Start asc"})
    j = json.loads(data)
    if len(j["value"]) != j["@odata.count"] or "@odata.nextLink" in j:
        raise ValueError("Official daily response requires more pages")
    items = {}
    for row in j["value"]:
        name = row["Name"]
        match = PATTERN.search(name)
        if not match:
            raise ValueError("Official catalogue included non-IW-raw product")
        stamps = [stamped(row["ContentDate"][key]) for key in ("Start","End")]
        for tag, t in zip(match.groups(), stamps, strict=True):
            from_name = datetime.strptime(tag, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc).timestamp()
            if abs(t - from_name) >= 1:
                raise ValueError("Name time and official acquisition differ by one second")
        items[name] = {"time_s":stamps, "utc":[utc(t) for t in stamps]}
    return day.date().isoformat(), dict(official_rows=len(j["value"]), products=items, receipt=metadata)


def run(cache):
    source, camera_receipt = body(MIT)
    text = BeautifulSoup(source, "html.parser").get_text(" ", strip=True)
    clips = parse_clips(text)
    days = sorted({datetime.fromtimestamp(a, timezone.utc).replace(hour=0, minute=0, second=0) for a,_ in clips})
    with ThreadPoolExecutor(4) as pool:
        daily = dict(pool.map(official, days))
    registry = runpy.run_path(str(HERE.parent/"sarfish_holdout_honduras_reference"/"probe.py"))["registry"](cache)
    hits = sorted(k for k, p in registry.items() if p.intersects(box(*BOSTON)))
    intervals = []
    for a,b in clips:
        day = utc(a)[:10]
        candidates = sorted((overlaps((a,b), v["time_s"]),name) for name,v in daily[day]["products"].items())
        intervals.append(dict(optical_interval_utc=[utc(a),utc(b)], optical_duration_s=b-a,
                              nearest_same_Utc_day_delay_seconds=round(candidates[0][0],3) if candidates else None,
                              within_tolerance_products=[name for gap,name in candidates if gap<=TOLERANCE]))
    return dict(official_product_catalogue=CDSE, official_daily=daily, camera_source=MIT, camera_receipt=camera_receipt,
                camera_clips=len(clips), conservative_region_bbox=BOSTON, rfinject_products_examined=len(registry),
                rfinject_source_candidates=hits, strict_tolerance_s=TOLERANCE, intervals=intervals,
                official_near_matches=sum(len(row["within_tolerance_products"]) for row in intervals),
                frames_or_raw_waveforms_read=0, independent_workpoint_scored=False,
                protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("ordinary_public_catalogue_cache", type=Path)
    args = p.parse_args()
    result = run(args.ordinary_public_catalogue_cache)
    (HERE/"receipt.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("camera_clips","official_near_matches","rfinject_source_candidates")}))
