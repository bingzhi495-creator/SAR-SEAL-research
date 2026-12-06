"""Match bounded NOAA SOCAT v2026 underway observation positions to known public RFInject geometry."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import quote

from pyproj import Transformer
import requests
from shapely.geometry import Point, Polygon
from shapely.ops import transform


URL = "https://data.pmel.noaa.gov/socat/erddap/tabledap/socat_v2026_fulldata.csv"
CASES = ("44A7", "5996", "E642", "D3C7", "82C1", "473C", "ADC5", "2AE9", "D14F", "C7E5",
         "CAB1", "3244", "3AED", "F2A8", "C1E0")
ACQUISITION = re.compile(r"(\d{8}T\d{6})_(\d{8}T\d{6})")
CAP = 60_000
UTC = timezone.utc


def public(url):
    for proxy in (True, False, True):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                with session.get(url, stream=True, auth=lambda req: req, timeout=(7, 16),
                                 headers={"Accept-Encoding": "identity"}) as response:
                    data = response.raw.read(CAP + 1, decode_content=True)
                    if len(data) > CAP:
                        raise ValueError("SOCAT bounded response exceeded its cap")
                    evidence = dict(url=response.url, http=response.status_code, bytes=len(data),
                                    sha256=sha256(data).hexdigest())
                    if response.status_code == 404 and b"nRows = 0" in data:
                        return [], evidence
                    if response.status_code != 200 or not data.startswith(b"time,latitude,longitude,platform_type,expocode"):
                        raise ValueError(f"Unexpected public SOCAT HTTP result {response.status_code}")
                    return list(csv.DictReader(StringIO(data.decode("utf-8"))))[1:], evidence
        except requests.exceptions.RequestException:
            if proxy:
                continue
    raise ValueError("SOCAT endpoint did not complete after bounded retries")


def source(cache):
    rows = {product: Polygon(max(info["points"], key=len)) for file in sorted(cache.glob("cmr[0-9]*.json"))
            for product, info in json.loads(file.read_bytes()).items()}
    selected = {product.split("_")[-1]: (product, geometry) for product, geometry in rows.items()
                if product.split("_")[-1] in CASES}
    if set(selected) != set(CASES) or any(not geometry.is_valid for _, geometry in selected.values()):
        raise ValueError("Incomplete known-parent set")
    return selected


def run_query(geom, projection, begin, end, box):
    x, y, X, Y = box
    fmt = lambda time: time.isoformat().replace("+00:00", "Z")
    parameters = (f"time,latitude,longitude,platform_type,expocode&time>={fmt(begin)}&time<={fmt(end)}"
                  f"&longitude>={x}&longitude<={X}&latitude>={y}&latitude<={Y}")
    rows, provenance = public(URL + "?" + quote(parameters, safe=",&=:-"))
    counts, distances, instants = Counter(), [], []
    parent_hits = 0
    fleet = set()
    for item in rows:
        point = Point(float(item["longitude"]), float(item["latitude"]))
        if not (x <= point.x <= X and y <= point.y <= Y):
            raise ValueError("SOCAT record outside queried rectangular bounds")
        moment = datetime.fromisoformat(item["time"].replace("Z", "+00:00"))
        if not begin <= moment <= end:
            raise ValueError("SOCAT record outside queried UTC time range")
        parent_hits += geom.covers(point)
        counts[item["platform_type"]] += 1
        fleet.add(item["expocode"])
        distances.append(projection[1].distance(transform(projection[0], point)) / 1000.)
        instants.append(moment)
    return dict(request=provenance, rows=len(rows), unique_platform_cruise_count=len(fleet), types=dict(counts),
                inside_exact_parent=parent_hits, nearest_to_parent_km=round(min(distances), 4) if distances else None,
                begin_utc=begin.isoformat(), end_utc=end.isoformat(), bounds_wgs84=list(box),
                first_observation_utc=min(instants).isoformat() if instants else None,
                last_observation_utc=max(instants).isoformat() if instants else None)


def check_case(item):
    code, (product, geometry) = item
    t0, t1 = (datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
              for text in ACQUISITION.search(product).groups())
    # EPSG:3035 preserves the established Baltic distance comparison, while
    # a local azimuthal projection is used for global outlying control scenes.
    centre = geometry.centroid
    crs = 3035 if -20 <= centre.x <= 35 and 43 <= centre.y <= 75 else (
        f"+proj=aeqd +lat_0={centre.y} +lon_0={centre.x} +datum=WGS84 +units=m +no_defs")
    mapping = Transformer.from_crs(4326, crs, always_xy=True).transform
    projection = mapping, transform(mapping, geometry)
    x, y, X, Y = geometry.bounds
    expanded = x-1, y-1, X+1, Y+1
    p3, p15 = timedelta(minutes=3), timedelta(minutes=15)
    exact = run_query(geometry, projection, t0-p3, t1+p3, geometry.bounds)
    near = run_query(geometry, projection, t0-p15, t1+p15, expanded)
    results = dict(parent_time_padding_180s=exact, regional_time_padding_900s=near)
    if code == "44A7":
        day = t0.replace(hour=0, minute=0, second=0, microsecond=0)
        stop = day + timedelta(days=1) - timedelta(seconds=1)
        results["parent_date"] = run_query(geometry, projection, day, stop, geometry.bounds)
        results["regional_date"] = run_query(geometry, projection, day, stop, expanded)
    return dict(code=code, product=product, start_utc_from_id=t0.isoformat(), stop_utc_from_id=t1.isoformat(),
                distance_projection=str(crs), **results)


def main(cache):
    parents = source(cache)
    with ThreadPoolExecutor(max_workers=6) as pool:
        result = list(pool.map(check_case, ((case, parents[case]) for case in CASES)))
    return dict(source_product="NOAA PMEL SOCAT v2026 full-data", scene_records=result,
                claim_scope="Only sampled public SOCAT platforms, no vessel or water denominator",
                new_formal_evaluations=0, new_qualifying_ship_points=0, native_waveform_bytes=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("public_catalogue_cache", type=Path)
    args = parser.parse_args()
    result = main(args.public_catalogue_cache)
    (Path(__file__).resolve().parent / "receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                                  encoding="utf-8")
    for result in result["scene_records"]:
        print(result["code"], result["parent_time_padding_180s"]["rows"], result["regional_time_padding_900s"]["rows"])
