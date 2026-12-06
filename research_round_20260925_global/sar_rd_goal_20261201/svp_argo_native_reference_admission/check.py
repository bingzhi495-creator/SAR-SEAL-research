"""Bounded public GPS archive and ordinary Sentinel-1 IW mother-footprint audit."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import runpy
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from shapely.geometry import Point, box


SCENES = {"82C1", "CAB1", "3244", "EB0C", "6669", "C1E0", "44A7", "2AE9", "5996"}
ENDPOINTS = {
    "svp": "https://erddap.ldl.ucsd.edu/erddap/tabledap/GDP_DMP_Position.csv",
    "argo": "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.csv",
}
FIELDS = {
    "svp": "wmo_ID,time,latitude,longitude,drogue",
    "argo": "platform_number,time,time_location,latitude,longitude,position_qc,positioning_system,direction",
}
MAX_BYTES = 256_000
UTC = timezone.utc
DAY = timedelta(days=1)


def time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def iso(value):
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def fetch(url):
    service = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "PublicMarineReferenceAudit/1.0"})
    for attempt in (1, 2):
        try:
            with urlopen(service, timeout=14) as response:
                body = response.read(MAX_BYTES + 1)
                status = response.status
        except HTTPError as error:
            with error:
                status = error.code
                body = error.read(2048)
        except (TimeoutError, URLError) as error:
            if attempt == 2:
                return None, dict(url=url, attempts=attempt, status="connection_failure", detail=str(error))
            continue
        receipt = dict(url=url, attempts=attempt, status=status, bytes=len(body), sha256=sha256(body).hexdigest())
        if status == 404 and b"Your query produced no matching results" in body:
            return [], dict(receipt, interpretation="official_empty")
        if status == 200 and len(body) <= MAX_BYTES:
            rows = list(csv.DictReader(StringIO(body.decode("utf-8"))))
            if not rows or rows[0].get("latitude") != "degrees_north":
                raise ValueError("Expected ERDDAP unit row before observations")
            return rows[1:], dict(receipt, interpretation="records")
        if status < 500 or attempt == 2:
            return None, dict(receipt, interpretation="unavailable_or_oversize")
    raise RuntimeError("Unreachable bounded retry state")


def select(source, polygon, start, end):
    x0, y0, x1, y1 = polygon.bounds
    constraints = [
        f"latitude>={math.floor((y0 - 0.2)*100)/100:.2f}",
        f"latitude<={math.ceil((y1 + 0.2)*100)/100:.2f}",
        f"longitude>={math.floor((x0 - 0.2)*100)/100:.2f}",
        f"longitude<={math.ceil((x1 + 0.2)*100)/100:.2f}",
    ]
    position = "time" if source == "svp" else "time_location"
    constraints += [f"{position}>={iso(start)}", f"{position}<={iso(end)}"]
    if source == "argo":
        constraints += [f"time>={iso(start-DAY)}", f"time<={iso(end+DAY)}", "pres<=5"]
    terms = "&".join((FIELDS[source], *constraints, "distinct()"))
    return fetch(f"{ENDPOINTS[source]}?{quote(terms, safe=',&:()')}")


def audit(source, polygon, begin, stop):
    rows, receipt = select(source, polygon, begin-DAY, stop+DAY)
    if rows is None:
        return {"receipt": receipt}
    subset = [row for row in rows if polygon.covers(Point(float(row["longitude"]), float(row["latitude"])))]
    if source == "argo":
        qualified = [row for row in subset if row["position_qc"] == "1"
                     and "GPS" in row["positioning_system"].upper() and row["direction"] == "A"]
    else:
        qualified = subset
    variable = "time_location" if source == "argo" else "time"
    stamps = [time(row[variable]) for row in qualified]
    offsets = [max((begin-t).total_seconds(), (t-stop).total_seconds(), 0) for t in stamps]
    clock_diff = ([(time(row["time_location"])-time(row["time"])).total_seconds() for row in qualified]
                  if source == "argo" else [])
    return dict(receipt=receipt, bbox_window=len(rows), mother_window=len(subset),
                candidate_mother_window=len(qualified), inside_raw_mother_clock=offsets.count(0),
                within_180_s_of_raw_interval=sum(o <= 180 for o in offsets),
                nearest_raw_interval_s=min(offsets, default=None),
                location_minus_profile_range_s=[min(clock_diff), max(clock_diff)] if clock_diff else None,
                source_rows_are_exact_event_truth=False)


def load_mothers(root):
    prior = runpy.run_path(str(root / "continuation_public/sarfish_holdout_honduras_reference/probe.py"))
    registry = prior["registry"](root / "independent_pass_inventory/catalog_cache")
    selected = {}
    for name, polygon in registry.items():
        key = name.removesuffix(".SAFE").rsplit("_", 1)[-1]
        if key in SCENES:
            _, begin, end = prior["parse"](name)
            selected[key] = (name, polygon, prior["utc"](begin), prior["utc"](end))
    if set(selected) != SCENES:
        raise ValueError("Expected fixed nine ordinary public IW products")
    return selected


def positive(source):
    rows, receipt = select(source, box(-46, 30, -36, 37),
                           time("2020-12-02T00:00:00Z"), time("2020-12-04T00:00:00Z"))
    return dict(receipt=receipt, returned_observations=len(rows) if rows is not None else None,
                pass_nonempty=bool(rows))


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--public-root", required=True, type=Path)
    arg.add_argument("--result", required=True, type=Path)
    options = arg.parse_args()
    mothers = load_mothers(options.public_root)
    with ThreadPoolExecutor(max_workers=5) as pool:
        controls = {source: pool.submit(positive, source) for source in ENDPOINTS}
        jobs = {key: {source: pool.submit(audit, source, *look[1:]) for source in ENDPOINTS}
                for key, look in mothers.items()}
        result = dict(
            utc=datetime.now(UTC).isoformat(), scope="read metadata and GPS only, no raw radar",
            protocol_sha256=sha256(Path(__file__).with_name("PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            controls={source: future.result() for source, future in controls.items()},
            scenes={key: dict(product=mothers[key][0], start=iso(mothers[key][2]), stop=iso(mothers[key][3]),
                              sources={source: future.result() for source, future in futures.items()})
                    for key, futures in jobs.items()},
            scored_RD=False,
        )
    options.result.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for key, scene in result["scenes"].items():
        print(key, {source: (out["receipt"]["status"], out.get("bbox_window"), out.get("mother_window"),
                             out.get("candidate_mother_window"), out.get("nearest_raw_interval_s"))
                    for source, out in scene["sources"].items()})
    print("controls", {key: row["returned_observations"] for key, row in result["controls"].items()})


if __name__ == "__main__":
    main()
