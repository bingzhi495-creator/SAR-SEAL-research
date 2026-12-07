"""Read public evidence for an independently timed civil ship in CAB1."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import re
from pathlib import Path
import runpy
import subprocess
import sys

import requests

HERE = Path(__file__).resolve().parent
NOAA = ("https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/"
        "nrt/daily/2020/12/icoads3.0.2_daily_updated_d20201227_c20230801.nc")
MAIB = "https://www.gov.uk/maib-reports"
PREMAR = "https://www.premar-manche.gouv.fr/uploads/manche/dossiers/9a5d874a8d3182ece8d3e28345595e9a.pdf"
FRENCH_REPORTS = (
    "https://www.bea-mer.developpement-durable.gouv.fr/IMG/pdf/beamer-fr_rapport-activite_2020.pdf",
    "https://www.bea-mer.developpement-durable.gouv.fr/IMG/pdf/beamer-fr_rapport-activite_2021.pdf",
)
TAKE_MIDPOINT = datetime(2020, 12, 27, 6, 6, 59, tzinfo=timezone.utc)


def download(url, cap, params=None):
    with requests.get(url, params=params, stream=True, auth=lambda req: req,
                      allow_redirects=False, timeout=(8, 20)) as r:
        r.raise_for_status()
        body = r.raw.read(cap + 1, decode_content=True)
        assert r.status_code == 200 and len(body) <= cap
        return body, {"url": r.url, "status": r.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest()}


def maib():
    from bs4 import BeautifulSoup
    params = {"date_of_occurrence[from]": "26/12/2020", "date_of_occurrence[to]": "28/12/2020"}
    body, proof = download(MAIB, 160_000, params)
    text = BeautifulSoup(body, "html.parser").get_text(" ", strip=True)
    assert "Occurred Between 26 December 2020" in text and "and 28 December 2020" in text
    m = re.search(r"Skip to results Filter ([\d,]+) reports?", text)
    assert m
    return proof | {"published_reports_within_filter": int(m.group(1).replace(",", ""))}


def report_text(item):
    import fitz
    url, cap, pages = item
    body, proof = download(url, cap)
    with fitz.open(stream=body, filetype="pdf") as pdf:
        parsed = [
            (i + 1, " ".join(pdf[i].get_text().casefold().split()))
            for i in pages if i < len(pdf)
        ]
        terms = ("26 décembre 2020", "27 décembre 2020", "27/12/2020", "tempête bella",
                 "27 décembre", "diverses", "bilan des enquetes techniques")
        return proof | {"pages": len(pdf), "pages_read": len(parsed),
                        "pages_with_terms": {k: [i for i, t in parsed if k in t] for k in terms}}


def event_rows(cache):
    join = runpy.run_path(str(HERE.parent / "manche_cab1_secmar_operational_raw_join" / "probe.py"))
    registry = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))["registry"]
    name, bounds = next((name, g) for name, g in registry(cache).items() if name.endswith("CAB1"))
    start, stop = join["product_clock"](name)
    entries, _ = join["active_operations"](start, stop, bounds)
    assert len(entries) == 3

    def boat(row):
        data, proof = join["public"](join["VESSELS"], {"operation_id__exact": row["operation_id"], "page_size": 20}, hide_query=True)
        assert data["meta"]["total"] == len(data["data"]) == 1
        ship, = data["data"]
        assert ship["operation_id"] == row["operation_id"]
        return ship, proof

    with ThreadPoolExecutor(3) as pool:
        matches = list(pool.map(boat, entries))
    ships, proofs = zip(*matches)
    aggregate = {
        "cases": len(entries),
        "cross": Counter(row["cross"] for row in entries),
        "alert_method": Counter(row["moyen_alerte"] for row in entries),
        "close_status": Counter(ship["resultat_flotteur"] for ship in ships),
        "unavailable_registration_count": sum(not ship["numero_immatriculation"] for ship in ships),
        "published_ship_position_time_present_count": 0,
        "metadata_receipts": list(proofs),
    }
    times = [(start.isoformat(), stop.isoformat()), ("2020-12-27T06:06:57.564949Z", "2020-12-27T06:06:57.583336Z"),
             ("2020-12-27T06:07:00.323235Z", "2020-12-27T06:07:00.341621Z")]
    locations = [(float(row["longitude"]), float(row["latitude"])) for row in entries]
    return {"polygon": list(bounds.exterior.coords), "window": times, "event_locations": locations}, aggregate


def hdf_counts(body, configuration):
    import h5py
    import numpy as np
    from shapely import contains_xy
    from shapely.geometry import Polygon
    polygon = Polygon(configuration["polygon"])
    with h5py.File(BytesIO(body)) as ds:
        lat = ds["lat"][:]
        lon = (ds["lon"][:] + 180) % 360 - 180
        hour = ds["HR"][:].astype(float)
        time = np.around(hour * 3600, 1)
        valid_date = np.array([b"".join(row) == b"20201227" for row in ds["date"][:]])
        platform = ds["PT"][:]
        assert ds["HR"].attrs["comment"] == b"precision: hundredths of hour"
        assert ds["lon"].attrs["units"] == b"degrees_east"
        west, south, east, north = polygon.bounds
        box = valid_date & (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
        inside = box & contains_xy(polygon, lon, lat)
        ship_platform = np.isin(platform, [1, 2, 3, 4, 5])
        here = (TAKE_MIDPOINT - TAKE_MIDPOINT.replace(hour=0, minute=0, second=0)).total_seconds()
        delta = np.abs(time - here)
        latrad = np.radians(lat)
        per_site = []
        for event_lon, event_lat in configuration["event_locations"]:
            term = np.sin(np.radians(lat - event_lat) / 2)**2
            term += np.cos(latrad) * np.cos(np.radians(event_lat)) * np.sin(np.radians(lon - event_lon) / 2)**2
            distance = 12742.0176 * np.arcsin(np.sqrt(np.clip(term, 0, 1)))
            eligible = valid_date & ship_platform
            local = {}
            for km in (1, 5, 10, 25):
                near = eligible & (distance <= km)
                local[str(km)] = {"within_180_seconds": int(np.count_nonzero(near & (delta <= 180))),
                                   "nearest_time_seconds": float(np.min(delta[near])) if np.any(near) else None}
            per_site.append(local)
        week = {}
        for idx, (lo, hi) in enumerate(configuration["window"]):
            interval = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in (lo, hi)]
            limits = [(v - v.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds() for v in interval]
            seconds_of_uncertainty = 18
            bracket = inside & (time + seconds_of_uncertainty >= limits[0]) & (time - seconds_of_uncertainty <= limits[1])
            week[str(idx)] = dict(total=int(np.count_nonzero(bracket)),
                                  ship_reports=int(np.count_nonzero(bracket & ship_platform)))
        def hist(mask):
            return dict(sorted(Counter(map(int, platform[mask])).items()))
        return {"all_archive_rows": len(lat), "day_bounds_platform_count": hist(box),
                "day_exact_polygon_platform_count": hist(inside), "nominal_clock_uncertainty_seconds": 18,
                "polygon_all_platform_reports_within_180_seconds": int(np.count_nonzero(inside & (delta <= 180))),
                "polygon_ship_reports_within_180_seconds": int(np.count_nonzero(inside & ship_platform & (delta <= 180))),
                "nearest_polygon_ship_report_seconds": float(np.min(delta[inside & ship_platform])) if np.any(inside & ship_platform) else None,
                "potential_intersection_after_clock_quantization": week, "event_neighborhoods": per_site,
                "platform_types_used": [1, 2, 3, 4, 5]}


def noaa(context, hdf_python=None):
    body, proof = download(NOAA, 4_800_000)
    assert len(body) == 4_733_214 and proof["sha256"] == "5efc11dcd80e7133c6cac357dba7484743525d24d6cde0dde93f79eb3c0f1fcb"
    if hdf_python is None:
        aggregate = hdf_counts(body, context)
    else:
        config = json.dumps(context).encode()
        data = len(config).to_bytes(4, "little") + config + body
        executed = subprocess.run([str(hdf_python), "-B", str(__file__), "--decode-stdin"],
                                  input=data, capture_output=True, check=True)
        aggregate = json.loads(executed.stdout)
    return proof | aggregate


def audit(cache, hdf_python):
    context, events = event_rows(cache)
    reports = [(FRENCH_REPORTS[0], 13_100_000, range(32)),
               (FRENCH_REPORTS[1], 8_100_000, range(32)), (PREMAR, 11_300_000, range(64))]
    with ThreadPoolExecutor(5) as pool:
        vessel_observations = pool.submit(noaa, context, hdf_python)
        british = pool.submit(maib)
        notices = [pool.submit(report_text, item) for item in reports]
        return {"cross_event_evidence": events, "maib_occurrence_search": british.result(),
                "french_public_reports": [item.result() for item in notices], "icoads": vessel_observations.result(),
                "independent_ship_positions_assignable_to_event_at_exposure": 0, "new_independent_scoring_area_km2": 0}


if __name__ == "__main__":
    if sys.argv[1:] == ["--decode-stdin"]:
        n = int.from_bytes(sys.stdin.buffer.read(4), "little")
        context = json.loads(sys.stdin.buffer.read(n))
        print(json.dumps(hdf_counts(sys.stdin.buffer.read(), context)))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("catalog_cache", type=Path)
        p.add_argument("receipt", type=Path)
        p.add_argument("--hdf-python", type=Path)
        opts = p.parse_args()
        opts.receipt.write_text(json.dumps(audit(opts.catalog_cache, opts.hdf_python), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


