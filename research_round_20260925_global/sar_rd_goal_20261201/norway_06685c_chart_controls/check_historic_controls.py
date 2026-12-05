"""Authoritative dated non-vessel chart controls for Norway 06685C."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import zipfile

import requests
import shapely
from shapely.geometry import shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
FOCUS = PUBLIC / "norway_06685c_focused_review_admission"
MEMBERSHIP = PUBLIC / "norway_06685c_ais_grid_membership"
sys.path[:0] = [str(FOCUS), str(MEMBERSHIP)]
from probe_focused_coverage import BURSTS, lookup_burst

NAV = "https://maps.kystverket.cloudgis.no/enterprise/rest/services/PROD/nfs_sistop_ekstern_prod/MapServer"
AQUA = "https://portal.fiskeridir.no/server/rest/services/fiskeridirWMS/MapServer"
OFFSHORE = "https://factpages.sodir.no/downloads/csv/fclPoint.zip"
CERT = "https://api.fiskeridir.no/nytek-public/api/v3/certificates"
NAV_FIELDS = (
    "objectid,nfs_status,beliggenhet,oppdatert_dato,opprettet_dato,malt_dato,"
    "gyldig_fra,gyldig_til,klasse,byggehoyde,bruk_status"
)
TARGET = "2024-03-11T15:43:46Z"
TARGET_DATE = TARGET[:10]
TIME_MS = datetime.fromisoformat(TARGET.replace("Z", "+00:00")).timestamp() * 1_000
AKVA_FIELDS = "loknr,klareringsdato,status_lokalitet,vannmiljo,plassering"
CERT_FIELDS = "loknr,status,sertif_fra_dato,sertif_til_dato,areatype"
LAYERS = (
    ("lights", NAV + "/3/query", NAV_FIELDS),
    ("indirect_lights", NAV + "/4/query", NAV_FIELDS),
    ("racon", NAV + "/8/query", NAV_FIELDS),
    ("fixed_marks", NAV + "/9/query", NAV_FIELDS),
    ("floating_marks", NAV + "/10/query", NAV_FIELDS),
    ("aquaculture_permit_points", AQUA + "/4/query", AKVA_FIELDS),
    ("aquaculture_certificate_polygons", AQUA + "/19/query", CERT_FIELDS),
)


def public(url, params=None, limit=210_000):
    for use_proxy in (True, False):
        try:
            with requests.Session() as session:
                session.trust_env = use_proxy
                with session.get(url, params=params, timeout=(6, 12),
                                 auth=lambda request: request, stream=True) as response:
                    response.raise_for_status()
                    body = response.raw.read(limit + 1, decode_content=True)
                    if len(body) > limit:
                        raise ValueError("Public authority result exceeded its planned read limit")
                    return body, {"url": url, "bytes": len(body), "http": response.status_code,
                                  "sha256": sha256(body).hexdigest()}
        except requests.RequestException:
            continue
    raise RuntimeError("Official public endpoint unavailable")


def map_query(entry, envelope):
    name, url, fields = entry
    spatial = {
        "geometry": ",".join(f"{v:.8f}" for v in envelope), "geometryType": "esriGeometryEnvelope",
        "inSR": 4326, "where": "1=1",
    }
    body, count_receipt = public(url, {**spatial, "f": "json", "returnCountOnly": "true"})
    n = json.loads(body)["count"]
    if n > 500:
        raise ValueError("Narrow query exceeded its declared complete-row limit")
    body, layer_receipt = public(url, {
        **spatial, "outSR": 4326, "outFields": fields, "f": "geojson", "resultRecordCount": 500,
        "returnGeometry": "true",
    })
    data = json.loads(body)
    features = data["features"]
    if len(features) != n or data.get("exceededTransferLimit"):
        raise ValueError("Spatial authority query was incomplete")
    values = [(feature["properties"], shape(feature["geometry"])) for feature in features]
    return name, (values, {"count": count_receipt, "records": layer_receipt, "features": n})


def historic_types(attrs):
    def past(field):
        return isinstance(attrs.get(field), (float, int)) and attrs[field] != 0 and attrs[field] <= TIME_MS
    measured = past("malt_dato")
    registered = past("opprettet_dato")
    first = attrs.get("gyldig_fra")
    last = attrs.get("gyldig_til")
    compatible = (not first or first <= TIME_MS) and (not last or last >= TIME_MS)
    dated = ((measured or registered) and compatible and attrs.get("nfs_status") == "Operativ")
    return {"measurement_not_later_than_radar": measured, "register_created_not_later_than_radar": registered,
            "operational_record_and_historical_timestamp_no_validity_conflict": dated,
            "explicit_dated_valid_from_before_radar_no_expiration_conflict": dated and bool(first)}


def dated_fixed_aggregate(fixed):
    attrs = [a for a, _ in fixed]
    dates = [
        datetime.fromtimestamp(a["malt_dato"] / 1_000, tz=timezone.utc).date().isoformat()
        for a in attrs if historic_types(a)["measurement_not_later_than_radar"]
    ]
    return {
        "authority_fixed_class_counts": dict(Counter(a["klasse"] for a in attrs)),
        "historical_survey_date_span_utc": [min(dates), max(dates)] if dates else None,
        "explicit_start_of_validity_count": sum(bool(a.get("gyldig_fra")) for a in attrs),
        "explicit_end_of_validity_count": sum(bool(a.get("gyldig_til")) for a in attrs),
    }


def certificate_lookup(site, historic=True):
    query = {"site-nr": site, "time": TARGET if historic else "now", "size": 20}
    body, receipt = public(CERT, query)
    data = json.loads(body)
    if data.get("totalPages", 0) > 1:
        raise ValueError("An explicitly small public site certificate list was paginated")
    rows = data.get("content")
    if not isinstance(rows, list) or len(rows) != data.get("totalElements"):
        raise ValueError("Unexpected certificate API response")
    return len(rows), receipt


def catalogue_report(named_layers, nominal, old_union, projected):
    summary = {}
    sites = set()
    control_site = None
    chosen_fixed = []
    for label, (rows, proof) in named_layers.items():
        in_nominal, in_old = [], []
        for attrs, geom in rows:
            on_old_grid = old_union.intersects(transform(projected, geom))
            if nominal.intersects(geom):
                in_nominal.append(attrs)
            if on_old_grid:
                in_old.append(attrs)
                if label == "fixed_marks" and historic_types(attrs)[
                        "operational_record_and_historical_timestamp_no_validity_conflict"]:
                    chosen_fixed.append((attrs, geom))
        result = {"source": proof, "within_two_ASF_polygons": len(in_nominal),
                  "within_prior_641_6043_km2_measured_geometry": len(in_old)}
        if label in {"lights", "indirect_lights", "racon", "fixed_marks", "floating_marks"}:
            for group, subset in (("within_ASF", in_nominal), ("within_prior_RD", in_old)):
                evidence = Counter()
                for attrs in subset:
                    evidence.update(k for k, supported in historic_types(attrs).items() if supported)
                result[group + "_chart_time_fields"] = dict(evidence)
            result["prior_RD_registry_types"] = dict(Counter(attrs["klasse"] or "unspecified" for attrs in in_old))
        if label == "aquaculture_certificate_polygons":
            sites.update(a["loknr"] for a in in_old if a.get("loknr") is not None)
            result["mapped_prior_RD_distinct_sites"] = len(sites)
            historic = [
                a for a in in_old
                if (a.get("sertif_fra_dato") or "later")[:10] <= TARGET_DATE
                <= (a.get("sertif_til_dato") or "")[:10]
            ]
            result["prior_RD_map_polygons_with_certificate_dates_covering_radar"] = len(historic)
            active = [
                a["loknr"] for a in in_nominal if a.get("loknr") is not None
                and a.get("areatype") == "PRODUCTION_UNIT" and a.get("status") == "ISSUED"
                and (a.get("sertif_fra_dato") or "later")[:10] <= "2026-12-05"
                <= (a.get("sertif_til_dato") or "")[:10]
            ]
            control_site = min(active) if active else None
        if label == "aquaculture_permit_points":
            result["prior_RD_distinct_permit_sites"] = len({a["loknr"] for a in in_old})
            result["prior_RD_distinct_sites_with_clearance_prior_to_radar"] = len({
                a["loknr"] for a in in_old if a.get("klareringsdato")
                and 0 < a["klareringsdato"] <= TIME_MS
            })
        summary[label] = result
    with ThreadPoolExecutor(max_workers=6) as pool:
        historic = list(pool.map(certificate_lookup, sorted(sites)))
    current = certificate_lookup(control_site, historic=False) if control_site is not None else None
    return summary, chosen_fixed, {
        "exact_target_utc": TARGET, "distinct_prior_RD_sites_queried": len(sites),
        "valid_records_returned_total_for_target": sum(n for n, _ in historic),
        "same_area_current_production_site_positive_control": (
            {"returned_records": current[0], **current[1]} if current else None
        ),
        "individual_target_reply_receipts_without_ids": [receipt for _, receipt in historic],
    }


def offshore_report(nominal, projected, old_union):
    body, receipt = public(OFFSHORE, limit=100_000)
    with zipfile.ZipFile(BytesIO(body)) as archive:
        info = archive.getinfo("fclPoint.csv")
        if info.file_size > 600_000:
            raise ValueError("CSV expanded beyond the planned registry input limit")
        table = list(csv.DictReader(StringIO(archive.read(info).decode("utf-8-sig"))))
    loaded = [(r, shapely.from_wkt(r["fclPointGeometryWKT"]))
              for r in table if r.get("fclPointGeometryWKT")]
    nominal_plane = transform(projected, nominal)
    nearby = [(r, transform(projected, point)) for r, point in loaded if not point.is_empty
              and 17 <= point.x <= 30 and 67 <= point.y <= 72]
    distances = [nominal_plane.distance(geom) for r, geom in nearby
                 if r.get("fclSurface") == "Y" and r.get("fclFixedOrMoveable", "").lower() == "fixed"]
    return {
        "source": receipt, "all_csv_records": len(table), "geocoded_records": len(loaded),
        "within_exact_ASF_polygons": sum(nominal.intersects(point) for _, point in loaded),
        "in_prior_RD_measured_domain": sum(old_union.intersects(geom) for _, geom in nearby),
        "registered_surface_facilities_within_150km_of_ASF": sum(
            r["fclSurface"] == "Y" and nominal_plane.distance(geom) <= 150_000
            for r, geom in nearby
        ),
        "nearest_catalogued_fixed_surface_facility_distance_km": min(distances) / 1_000 if distances else None,
    }


def compare_new_grid(fixed, prior, projected):
    import match
    data = match.lock_geometry()
    maps, receipts = match.cells_and_times(data, prior)
    group_sets = {g: maps[g]["cells"][250]["focus_6_shared"] for g in (30, 33)}
    hits = []
    for _, point in fixed:
        x, y = projected(point.x, point.y)
        ix = match.cell_at((x, y), 250)
        hits.append([g for g, mask in group_sets.items() if ix in mask])
    return {
        "both_groups_union_km2": len(set.union(*group_sets.values())) / 16,
        "prior_dated_fixed_marks_in_updated_conditional_grid_union": sum(bool(h) for h in hits),
        "prior_dated_fixed_marks_in_updated_conditional_grid_by_group": {
            g: sum(g in h for h in hits) for g in group_sets
        },
        "exact_ordinary_replay_input_received_bytes": sum(r["bytes"] for r in receipts),
        "exact_ordinary_replay_metadata_only_no_science_waveform_reads": True,
    }


def main(old, cache, geometry_deps, no_updated_grid):
    sys.path.append(str(cache / "deps"))
    if geometry_deps is not None:
        sys.path.append(str(geometry_deps))
    from pyproj import Transformer
    projected = Transformer.from_crs(4326, 3035, always_xy=True).transform
    geometries = {
        group: shapely.from_wkb((old / f"domain_{group}.wkb").read_bytes())
        for group in BURSTS
    }
    old_rd = unary_union(list(geometries.values()))
    if abs(old_rd.area / 1e6 - 641.604291096447) > 1e-8:
        raise ValueError("Ordinary previous RD scope does not agree with published area")
    with ThreadPoolExecutor(max_workers=7) as pool:
        subsets = dict(pool.map(lookup_burst, BURSTS.items()))
        nominal = unary_union([values[0] for values in subsets.values()])
        w, s, e, n = nominal.bounds
        buffered_extent = w - .05, s - .04, e + .05, n + .04
        rows = dict(pool.map(lambda entry: map_query(entry, buffered_extent), LAYERS))
        source_summary, fixed, certificate_summary = catalogue_report(rows, nominal, old_rd, projected)
        offshore = offshore_report(nominal, projected, old_rd)
    physical_results = None
    if not no_updated_grid:
        prior = json.loads((PUBLIC / "norway_06685c_focused_clock_water/audit.json").read_bytes())
        physical_results = compare_new_grid(fixed, prior, projected)
    return {
        "historical_target_utc": TARGET,
        "group_metadata_receipts": {group: row[1] for group, row in subsets.items()},
        "bounded_public_map_query_extent": buffered_extent,
        "prior_measured_domain_union_km2": old_rd.area / 1e6,
        "updated_250m_conditional_domain": physical_results,
        "fixed_object_controls_that_meet_dated_chart_rule_prior_RD": len(fixed),
        "fixed_object_authority_date_summary": dated_fixed_aggregate(fixed),
        "official_chart_and_farm_registry": source_summary,
        "certificates_timed_query": certificate_summary,
        "offshore_registry": offshore,
        "individual_locations_or_identifiers_written": False,
        "whole_scene_independent_vessel_truth": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordinary-geometry", required=True, type=Path)
    parser.add_argument("--public-cache", required=True, type=Path)
    parser.add_argument("--geometry-deps", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-updated-grid", action="store_true")
    a = parser.parse_args()
    result = main(a.ordinary_geometry, a.public_cache, a.geometry_deps, a.no_updated_grid)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
