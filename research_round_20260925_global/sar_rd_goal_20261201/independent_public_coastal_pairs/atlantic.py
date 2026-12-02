"""Admit two historical UK and Irish Atlantic parent footprints against independent underway archives."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import requests
import shapely
from shapely.geometry import MultiLineString, shape
from shapely.ops import unary_union


HERE = Path(__file__).resolve().parent
PRODUCTS = {
    "2020-12-03": "s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr",
    "2024-07-13": "s1a-iw-raw-s-vh-20240713t182326-20240713t182358-054746-06aa71.zarr",
}


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def footprints(data, geo):
    cache = data / "independent_pass_inventory/catalog_cache"
    records = {}
    for path in cache.glob("cmr*.json"):
        records.update(json.loads(path.read_bytes()))
    ocean = json.loads((cache / "ocean.json").read_bytes())["features"]
    result = {}
    for day, product in PRODUCTS.items():
        raw, = [geo.rings(value["points"]) for key, value in records.items() if geo.product_match(key, product)]
        water = unary_union([shapely.make_valid(shape(r["geometry"])).intersection(raw) for r in ocean])
        times = [datetime.strptime(s, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                 for s in product.upper().split("-")[5:7]]
        assert times[0].date().isoformat() == day and (times[1] - times[0]).total_seconds() == 32
        assert not raw.is_empty and geo.projected_km2(water) > 0
        result[day] = (*times, raw, water, geo.projected_km2(water))
    return result


def infomar(day, domain, cache):
    start, end, raw, water, _ = domain
    url = "https://infomar.marine.ie/arcgis/rest/services/INFOMAR/TracklinesFeatureService/MapServer/"
    url += {"2020-12-03": "11", "2024-07-13": "7"}[day]
    next_day = (start.date() + timedelta(days=1)).isoformat()
    params = dict(f="json", where=f"MINTIME < '{next_day}' AND MAXTIME >= '{day}'",
                  outFields="MINTIME,MAXTIME", outSR="4326", returnZ="false", returnM="false")
    file = cache / ("infomar_" + day + ".json")
    if file.exists():
        obj = json.loads(file.read_bytes())
    else:
        r = requests.get(url + "/query", params=params, timeout=(12, 30))
        r.raise_for_status()
        obj = r.json()
        assert "features" in obj and not obj.get("exceededTransferLimit")
        file.write_bytes(r.content)
    assert "features" in obj and not obj.get("exceededTransferLimit")
    if obj["features"]:
        assert obj["spatialReference"]["wkid"] == 4326
    counts = Counter()
    nearest = []
    for feature in obj["features"]:
        line = MultiLineString(feature["geometry"]["paths"])
        assert line.is_valid and not line.is_empty
        clock = [datetime.fromisoformat(" ".join(feature["attributes"][k].split()))
                 for k in ("MINTIME", "MAXTIME")]
        assert clock[0] <= clock[1]
        assert clock[0].date().isoformat() <= day <= clock[1].date().isoformat()
        # The service exposes string timestamps without a timezone. Test both
        # UTC and Irish civil time for this date without inferring per-vertex times.
        summer = int(day == "2024-07-13")
        offsets = [0, summer] if summer else [0]
        dt = [max(0., (start.replace(tzinfo=None) + timedelta(hours=offset) - clock[1]).total_seconds(),
                  (clock[0] - end.replace(tzinfo=None) - timedelta(hours=offset)).total_seconds())
              for offset in offsets]
        nearest.append(dt[0])
        for scope, keep in (("any", True), ("parent", raw.intersects(line)), ("water", water.intersects(line))):
            if not keep:
                continue
            counts[scope + "_day"] += 1
            counts[scope + "_within_30s_either_clock"] += int(min(dt) <= 30)
            counts[scope + "_within_300s_either_clock"] += int(min(dt) <= 300)
    return dict(source=url, authority="Geological Survey Ireland and Marine Institute",
                observations_are="Survey-line intervals and polylines; the 2024 metadata describes a usually AIS-derived trackline product.",
                rows=len(obj["features"]), parent_intersecting_lines=counts["parent_day"],
                water_intersecting_lines=counts["water_day"],
                any_line_within_30s_either_clock=counts["any_within_30s_either_clock"],
                any_line_within_300s_either_clock=counts["any_within_300s_either_clock"],
                nominal_water_line_within_30s_either_clock=counts["water_within_30s_either_clock"],
                nominal_water_line_within_300s_either_clock=counts["water_within_300s_either_clock"],
                nearest_line_interval_to_acquisition_s_assuming_utc=round(min(nearest), 3) if nearest else None,
                clock_sensitivity="UTC and local civil time both tested; individual vertex times were not inferred.")


def main(project, data):
    sys.path.insert(0, str(project / "denmark_sar_teacher/private/geodeps"))
    geo = module("public_geo", "north_atlantic_source_check/coverage.py")
    nav = module("public_underway", "norway_vessel_references/research_minutes.py")
    nav.DAYS = tuple(PRODUCTS)
    nav.CATCACHE = data / "public_identity_evidence/public_data"
    cache = data / "independent_public_coastal_pairs/atlantic"
    cache.mkdir(parents=True, exist_ok=True)
    original = nav.get

    def get(url):
        dest = cache / sha256(url.encode()).hexdigest()
        if dest.exists():
            return dest.read_bytes()
        payload = original(url)
        dest.write_bytes(payload)
        return payload

    nav.get = get
    domains = footprints(data, geo)
    picks, inventory = nav.select_days()
    print("Retained file counts", Counter(day for day, _ in picks), flush=True)
    days = {}
    epoch = datetime(1980, 1, 1, tzinfo=timezone.utc)
    for day in PRODUCTS:
        start, end, raw, water, area = domains[day]
        count = Counter()
        counts_grade = Counter()
        gaps = []
        nearest = []
        lo, hi = [(t - epoch).total_seconds() for t in (start, end)]
        items = [v for (date, _), v in picks.items() if day == date]
        with ThreadPoolExecutor(6) as pool:
            for t, lon, lat, invalid, grade, _ in pool.map(lambda item: nav.variables(day, item), items):
                delta = np.maximum.reduce([lo - t, t - hi, np.zeros(len(t))])
                valid = np.ones(len(t), bool)
                within_raw = shapely.intersects_xy(raw, lon, lat)
                within_water = shapely.intersects_xy(water, lon, lat)
                assert np.all(~within_water | within_raw)
                if within_water.any():
                    nearest.append(float(delta[within_water].min()))
                counts_grade[nav.GRADE[grade]] += 1
                count["invalid_rows"] += invalid
                count["distinct_platform_minutes"] += len(np.unique(np.floor(t / 60)))
                gaps.extend(np.diff(np.sort(t)).tolist())
                for name, space in (("global", valid), ("parent", within_raw), ("water", within_water)):
                    for period, timing in (("day", valid), ("during", delta == 0), ("within_30s", delta <= 30),
                                           ("within_300s", delta <= 300)):
                        sel = timing & space
                        count[f"{name}_{period}_rows"] += int(sel.sum())
                        count[f"{name}_{period}_platforms"] += int(sel.any())
        mi = nav.institute(day, domains[day])
        mi = {k.replace("nominal_norwegian_water", "water"): v for k, v in mi.items()}
        days[day] = dict(
            official_radar_product=PRODUCTS[day], parent_start_utc=start.isoformat(),
            parent_end_utc=end.isoformat(), parent_area_km2=round(geo.projected_km2(raw), 3),
            parent_water_area_km2=round(area, 3), samos_selected_files=len(items),
            samos_grade=dict(counts_grade), samos_counts=dict(count),
            samos_median_spacing_sec=float(np.median(gaps)) if gaps else None,
            samos_closest_water_record_distance_from_acquisition_seconds=min(nearest, default=None),
            irish_marine_institute=mi, infomar_survey_lines=infomar(day, domains[day], cache),
        )
    assert all(v["samos_counts"]["water_within_300s_rows"] == 0
               and v["irish_marine_institute"].get("water_within_5min_observations", 0) == 0
               and v["infomar_survey_lines"]["nominal_water_line_within_300s_either_clock"] == 0
               for v in days.values()), "Candidate appeared. Verify burst before publishing."
    report = dict(source_catalogues=inventory, radar_geometry="Source-bound NASA CMR L0 enclosing polygon; Natural Earth v5.1.2 1:10 million ocean, EPSG:6933 area after densification at 0.025 degrees; nominal exposure only.",
        temporal_scope="Inclusive 32 s parent interval, 30 and 300 s outward on both sides. Day totals indicate sample availability only. No position interpolation.",
        samos_archive="https://tds.coaps.fsu.edu/thredds/catalog_samos.xml",
        samos_profile="SAMOS scientific shipboard archive including research and selected voluntary observing ships; platforms are counted independently for each source and date.",
        marine_institute_source="https://erddap.marine.ie/erddap/info/imipublicunderway/index.html",
        marine_institute_license="CC BY 4.0",
        broader_ais_search=[
            dict(source="https://datamap.gov.wales/layergroups/appdata-wg-marine:ais_transit_line_2019/metadata_detail",
                 coverage="Welsh Government / UK MMO Open Government Licence transit-line layer covers 2019."),
            dict(source="https://assets.publishing.service.gov.uk/media/6447a18af126830011ca675a/MMO1264_U12m_Fishing.pdf",
                 coverage="UK MMO1264 inventories historical public anonymised products through 2019. Later unpublished holdings are outside this check."),
            dict(source="https://data.gov.ie/en_GB/dataset/cargo-and-tanker-vessel-density1",
                 coverage="Irish government/EMODnet product publishes aggregate 1 km density cells derived from purchased AIS data."),
            dict(source="https://doi.org/10.3389/fmars.2023.1223134",
                 coverage="Irish Marine Institute research reports internal licensed use of the study's Coast Guard AIS. Individual records from that study cannot be redistributed."),
        ],
        scoped_ais_result="Anonymously accessible fleet-wide dated fixes for these acquisitions were not verified. Irish survey-line queries were executed separately.",
        burst_pairs_examined=0, basis_for_stopping="No reference entered the joint parent-water and inclusive five-minute screen.",
        days=days, exhaustive_ship_ground_truth=False, detection_performance=None)
    path = HERE / "atlantic.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Aggregate written", path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    main(args.project, args.data)

