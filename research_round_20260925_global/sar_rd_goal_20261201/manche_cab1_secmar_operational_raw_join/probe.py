"""Compare French civil operation intervals and public native CAB1 VH groups."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import runpy

from shapely.geometry import Point, Polygon


HERE = Path(__file__).resolve().parent
RAW = runpy.run_path(str(HERE.parent / "manche_cab1_timestamp_reference" / "probe.py"))
TABLE = "https://tabular-api.data.gouv.fr/api/resources/"
OPERATIONS = TABLE + "fae6bc13-fe4c-4838-b281-b16628b7babe/data/"
VESSELS = TABLE + "ae0e17e4-7117-45f0-80c4-b11b38f31c5c/data/"
CMR = "https://cmr.earthdata.nasa.gov/search/"
GROUPS = {"008_015815_IW3": 19, "008_015816_IW3": 22}
SECONDARY_CASES = {"82C1", "3E2A", "79BF", "40DA", "D3C7", "5659", "6CC0", "2D3D", "D14F", "85AF"}
UTC = timezone.utc


def clock(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)


def product_clock(name):
    return [datetime.strptime(t, "%Y%m%dT%H%M%S").replace(tzinfo=UTC) for t in name.split("_")[5:7]]


def public(url, params, cap=120_000, hide_query=False):
    data, receipt = RAW["official_read"](url, cap, params=params)
    if receipt["http"] != 200:
        raise RuntimeError(f"Unexpected response from {url}: {receipt['http']}")
    if hide_query:
        receipt["source"] = url
    return json.loads(data), receipt


def active_operations(start, stop, geometry, use_day_prefilter=False):
    w, s, e, n = geometry.bounds
    request = {"date_heure_reception_alerte__less": stop.isoformat(), "date_heure_fin_operation__greater": start.isoformat(),
               "longitude__greater": w, "longitude__less": e, "latitude__greater": s, "latitude__less": n, "page_size": 100}
    if use_day_prefilter:
        request["date_heure_reception_alerte__greater"] = (start - timedelta(days=1)).isoformat()
        request["date_heure_reception_alerte__less"] = (stop + timedelta(days=1)).isoformat()
        del request["date_heure_fin_operation__greater"]
    data, receipt = public(OPERATIONS, request)
    if data["meta"]["total"] != len(data["data"]):
        raise ValueError("Incomplete operation table")
    valid_loc = [row for row in data["data"] if row["longitude"] is not None and row["latitude"] is not None]
    in_poly = [row for row in valid_loc if geometry.covers(Point(float(row["longitude"]), float(row["latitude"])))]
    active = [row for row in in_poly if row["date_heure_fin_operation"] and
              clock(row["date_heure_reception_alerte"]) <= stop and start <= clock(row["date_heure_fin_operation"])]
    return active, {"query_receipt": receipt, "table_rows_in_bounding_box": len(data["data"]),
                    "case_points_in_nominal_parent": len(in_poly), "time_overlapping_rows_in_parent": len(active)}


def case(row, t0, t1):
    ship_rows, ship_receipt = public(VESSELS, {"operation_id__exact": row["operation_id"], "page_size": 50}, hide_query=True)
    if ship_rows["meta"]["total"] != len(ship_rows["data"]) or any(x["operation_id"] != row["operation_id"] for x in ship_rows["data"]):
        raise ValueError("Public vessel rows did not join with the event identity")
    lon, lat = row["longitude"], row["latitude"]
    scan, scan_receipt = public(CMR + "granules.umm_json", {
        "collection_concept_id": "C2709161906-ASF", "point": f"{lon},{lat}",
        "temporal": f"{t0.isoformat()},{t1.isoformat()}", "page_size": 40,
    }, hide_query=True)
    if scan["hits"] != len(scan["items"]):
        raise ValueError("Incomplete catalogue response")
    pols = {}
    for item in scan["items"]:
        m = item["umm"]
        if "_024884_02F5F6_" not in m["InputGranules"][0]:
            continue
        poly, = m["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        bounds = Polygon([(v["Longitude"], v["Latitude"]) for v in poly["Boundary"]["Points"]])
        if not bounds.covers(Point(float(lon), float(lat))):
            continue
        attrs = {a["Name"]: a["Values"][0] for a in m["AdditionalAttributes"]}
        record = m["TemporalExtent"]["RangeDateTime"]
        pols[attrs["POLARIZATION"]] = {"id": item["meta"]["concept-id"], "physical_burst": attrs["BURST_ID_FULL"],
                                      "utc": [record["BeginningDateTime"], record["EndingDateTime"]]}
    assert set(pols) == {"VV", "VH"} and pols["VH"]["physical_burst"] == pols["VV"]["physical_burst"]
    first = clock(row["date_heure_reception_alerte"])
    last = clock(row["date_heure_fin_operation"])
    samplestart, sampleend = map(clock, pols["VH"]["utc"])
    assert first <= samplestart < sampleend <= last
    return {
        "alert_close_utc": [first.isoformat(), last.isoformat()], "time_gap_s_between_alert_and_burst_start": (samplestart - first).total_seconds(),
        "operational_event_type": row["type_operation"], "disposition": row["zone_responsabilite"],
        "joined_classifications": dict(Counter(v["type_flotteur"] for v in ship_rows["data"])),
        "associated_floating_object_records": len(ship_rows["data"]), "public_vessel_metadata_query": ship_receipt,
        "public_burst_clock_geometry_query": scan_receipt, "same_datatake_focused_burst": pols,
    }


def audit(cache):
    cache_reader = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))["registry"]
    sources = cache_reader(cache)
    name, geometry = next((n, g) for n, g in sources.items() if n.endswith("CAB1"))
    t0, t1 = product_clock(name)
    ops, core = active_operations(t0, t1, geometry)
    subsets = [(n[-4:], n, g) for n, g in sources.items() if n[-4:] in SECONDARY_CASES]
    with ThreadPoolExecutor(max_workers=4) as pool:
        classifications = list(pool.map(lambda row: case(row, t0, t1), ops))
        side_screen = dict(pool.map(lambda a: (a[0], active_operations(*product_clock(a[1]), a[2], use_day_prefilter=True)[1]), subsets))
    representatives = {row["same_datatake_focused_burst"]["VH"]["physical_burst"]: row["same_datatake_focused_burst"]["VH"] for row in classifications}
    with ThreadPoolExecutor(max_workers=2) as pool:
        measurements = list(pool.map(RAW["measured_window"], GROUPS.values()))
    for key, r in zip(GROUPS, measurements):
        nominal = representatives[key]
        computed = clock(r["first_last_packet_utc"][0])
        delay_us = round((computed - clock(nominal["utc"][0])).total_seconds() * 1e6)
        if abs(delay_us) > 50 or r["swath"] != "IW3":
            raise ValueError("Related sample does not match its same-acquisition burst clock")
        r.update(related_nominal_burst=key, first_packet_minus_nominal_burst_start_microseconds=delay_us,
                 pulse_and_range_sample_has_no_event_point_registration=True)
    return {
        "same_take_raw_parent": name, "parent_time_utc": [t0.isoformat(), t1.isoformat()],
        "open_secmar_operations": core, "active_case_count_in_parent": len(classifications),
        "nominal_event_footprint_and_active_interval_match": classifications,
        "secondary_narrow_day_catalogue_checks": side_screen,
        "native_VH_signal_diagnostics": measurements, "archive_keeps_events_not_trajectory": True,
        "published_exposure_time_ship_point_established": False, "complete_scene_census_established": False,
        "new_formal_scored_area_km2": 0, "independent_full_scene_score": None, "individual_records_saved": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(audit(args.cache), indent=2) + "\n", encoding="utf-8")
