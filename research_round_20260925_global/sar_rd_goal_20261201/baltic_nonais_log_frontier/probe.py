"""Screen bounded, independent public navigation sources against ordinary RFInject."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from math import asin, cos, radians, sin, sqrt
from urllib.parse import urlsplit
import re
import runpy

import numpy as np
import pymupdf
import requests
from shapely.geometry import Point, box, shape

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CRUISE_URL = ("https://www.fiskeridir.no/english/marine-scientific-research/cruises-2025/"
              "_/attachment/inline/89d273ee-e881-4e73-b85f-e3730d48002b%3A"
              "db55d17e7d062b37c46928d7017f31e238aacc90/IOPAN_AREX2025_cruise_report_EN.pdf")
INCIDENT_URL = "https://redakcja.www.gov.pl/attachment/b9bd6c3c-c7e4-4a6d-bf52-079deee11f59"
PORT_URL = "https://api.dane.gov.pl/1.4/datasets/1468/resources"
HYDRO_URL = "https://opendap.iopan.pl/opendap/data/nc/IOPAN_Baltic_1997_2024/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
OPEN_WATERS = "https://ais.openwaters.io/v1/vessels/"
GULF = (18.5, 54.32, 19., 54.72)
CASE = ("2025-08-20T06:00:00Z", "2025-08-20T09:00:00Z")
DAY = ("2025-08-20T00:00:00Z", "2025-08-20T23:59:59Z")
L0 = ("C1214470561-ASF", "C1214470532-ASF", "C4175250274-ASF", "C4175250286-ASF")
GATES = (0, 30, 60, 180)


def fetch(url, cap, *, params=None):
    reply = None
    for i in range(3):
        try:
            with requests.get(url, params=params, stream=True, timeout=(12, 22),
                              auth=lambda req: req) as r:
                r.raise_for_status()
                body = r.raw.read(cap + 1, decode_content=True)
                reply = {"url": r.url, "http": r.status_code, "bytes": len(body),
                         "sha256": sha256(body).hexdigest()}
                break
        except (requests.ConnectionError, requests.Timeout) as exc:
            if i == 2:
                raise RuntimeError(f"Bounded anonymous response unavailable: {url}") from exc
    if not 0 < len(body) <= cap:
        raise ValueError("Empty or oversized anonymous response")
    return body, reply


def moments(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def clock(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def source_port():
    body, receipt = fetch(PORT_URL, 100_000, params={"page_size": 100})
    j = json.loads(body)
    assert len(j["data"]) == j["meta"]["count"] and not j["links"].get("next")
    rows = [x["attributes"] for x in j["data"]]
    dates = [x["data_date"] for x in rows]
    return receipt | {"resources": len(rows),
        "latest_resource_data_date": max(dates),
        "resource_titles_with_2025": sum("2025" in x["title"] for x in rows),
        "contains_2025_target_archive_resource": any(x.startswith("2025") for x in dates)}


def source_ais(key, date):
    start, stop = date
    body, receipt = fetch(OPEN_WATERS + key + "/track", 1_000_000,
                          params={"from": start, "to": stop, "interval": 0})
    # Retain the official aggregate control source, without ship identifiers.
    receipt["url"] = OPEN_WATERS + "{mmsi}/track"
    values = json.loads(body)
    prop = values["properties"]
    assert values["type"] == "Feature" and (prop["from"], prop["to"]) == date
    assert prop["points"] == len(prop["times"])
    return receipt | {"from": start, "to": stop, "positions": prop["points"],
                      "truncated": prop["truncated"],
                      "returned_interval_s": prop["interval"],
                      "attribution_types": sorted(values["attribution"])}


def source_cruise(groups):
    body, receipt = fetch(CRUISE_URL, 5_000_000)
    with pymupdf.open(stream=body) as doc:
        pages = len(doc)
        header = "\n".join(doc[i].get_text() for i in (34, 35))
        assert "UTC" in header
        values = doc[36].get_text()
    pattern = (r"24\.07\.2025 (\d\d:\d\d)\s+(\d{2})\s+(\d+,\d+)\s+"
               r"(\d{1,3})\s+(\d+,\d+)")
    records = {tuple(m) for m in re.findall(pattern, values)}
    assert len(records) == 3
    convert = lambda deg, minute: int(deg) + float(minute.replace(",", "."))/60
    points = [(moments("2025-07-24T" + t + ":00Z"),
               Point(convert(dlon, mlon), convert(dlat, mlat)))
              for t, dlat, mlat, dlon, mlon in sorted(records)]
    scores = {}
    for g, (first, last, geometry) in groups.items():
        seconds = [max((first-t).total_seconds(), (t-last).total_seconds(), 0)
                   for t, _ in points]
        scores[g] = {"nearest_log_time_offset_s": round(min(seconds), 6),
                     "positions_inside_nominal_burst": sum(geometry.covers(p) for _, p in points),
                     "positions_inside_nominal_burst_and_180s": sum(
                        (dt <= 180 and geometry.covers(p)) for dt, (_, p) in zip(seconds, points))}
    return receipt | {"pdf_pages": pages, "parsed_page_1_indexed": 37,
                      "duplicate_cast_samples_collapsed_to_events": len(points),
                      "min_latitude_deg_rounded": round(min(p.y for _, p in points), 2),
                      "burst_join": scores}


def source_incident():
    body, receipt = fetch(INCIDENT_URL, 4_000_000)
    with pymupdf.open(stream=body) as doc:
        cover = doc[0].get_text()
        assert "20 sierpnia 2025" in cover and "078/25" in cover
        pages = len(doc)
    return receipt | {"pdf_pages": pages, "report": "078/25", "report_date": "2025-08-20",
                      "public_utc_window_for_catalogue_qualification": list(CASE),
                      "contains_navigational_figures_and_shore_cctv": True}


def cmr_case(date):
    body, receipt = fetch(CMR, 200_000, params={"page_size": 100,
        "bounding_box": ",".join(str(x) for x in GULF),
        "collection_concept_id[]": L0, "temporal": ",".join(date)})
    values = json.loads(body)
    size = len(values["items"])
    assert values["hits"] == size
    names = {i["umm"]["GranuleUR"].split("-")[0]: i["umm"]["TemporalExtent"]["RangeDateTime"]
             for i in values["items"]}
    return receipt | {"granule_records": size, "independent_l0_parents": names}


def cdse_case(date):
    p = ("18.5 54.32,19 54.32,19 54.72,18.5 54.72,18.5 54.32")
    query = (f"Collection/Name eq 'SENTINEL-1' and contains(Name,'_RAW__0S') "
             f"and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({p}))') "
             f"and ContentDate/Start le {date[1]} and ContentDate/End ge {date[0]}")
    body, receipt = fetch(CDSE, 150_000, params={"$filter": query, "$top": 100,
                                               "$select": "Name,ContentDate"})
    values = json.loads(body)
    assert "@odata.nextLink" not in values
    return receipt | {"independent_l0_parents": {i["Name"].removesuffix(".SAFE"): i["ContentDate"]
                                                for i in values["value"]}}


def read_hydro(name):
    url = HYDRO_URL + f"IOPAN_{name}.nc"
    body, receipt = fetch(url + ".ascii?time.time,lat.lat,lon.lon", 160_000)
    columns = {}
    for line in body.decode().splitlines():
        match = re.fullmatch(r"(lat|lon|time)\.\1, (.+)", line)
        if match:
            columns[match[1]] = np.array([float(x) for x in match[2].split(", ")])
    assert set(columns) == {"time", "lat", "lon"} and len({len(col) for col in columns.values()}) == 1
    values = [columns[k] for k in ("time", "lon", "lat")]
    t, x, y = values
    good = np.isfinite(values).all(0) & (abs(x) <= 180) & (abs(y) <= 90)
    return name, (t[good], x[good], y[good]), receipt | {
        "coordinate_rows": len(t), "valid_rows": int(good.sum()),
        "first_last_utc": [clock(t[good].min()), clock(t[good].max())]}


def cross_query(item):
    name, (time, lon, lat), _ = item
    margin = .05
    west,south,east,north = (lon.min()-margin,lat.min()-margin,lon.max()+margin,lat.max()+margin)
    p = f"{west} {south},{east} {south},{east} {north},{west} {north},{west} {south}"
    ts, te = (datetime.fromtimestamp(t,timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z")
              for t in (time.min()-180,time.max()+180))
    f = (f"Collection/Name eq 'SENTINEL-1' and contains(Name,'_RAW__0S') "
         f"and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({p}))') "
         f"and ContentDate/Start le {te} and ContentDate/End ge {ts}")
    b, receipt = fetch(CDSE, 500_000, params={"$filter":f,"$top":100,
                                            "$select":"Name,ContentDate,GeoFootprint"})
    values = json.loads(b)
    assert "@odata.nextLink" not in values
    sets = {}
    for i in values["value"]:
        dates = i["ContentDate"]
        polygon = shape(i["GeoFootprint"])
        assert polygon.is_valid and not polygon.is_empty
        a,e = [moments(dates[k]).timestamp() for k in ("Start","End")]
        dist = np.maximum(np.maximum(a-time,time-e),0)
        inside = np.array([polygon.covers(Point(x,y)) for x,y in zip(lon,lat)])
        if inside.any():
            sets[i["Name"].removesuffix(".SAFE")] = {
                "inside_polygon":int(inside.sum()),
                "minimum_utc_offset_inside_s":float(dist[inside].min()),
                "synced": {str(k):int((inside & (dist<=k)).sum()) for k in GATES}}
    # Catalogue URL has the vessel track bounding rectangle. Keep only its template.
    receipt["url"] = CDSE
    return name, receipt | {"records_within_cruise_metadata_envelope":len(values["value"]),
                            "inside_actual_product_polygon":sets,
                            "timing_preselection_utc": [ts,te]}

def bracketing_0924(profile):
    name, (t, x, y), _ = profile
    assert name == "B0924"
    a, b = [moments(x).timestamp() for x in ("2024-09-18T16:36:51Z", "2024-09-18T16:37:23Z")]
    mid = (a+b)/2
    i = np.where(t<mid)[0][np.argmax(t[t<mid])]
    j = np.where(t>mid)[0][np.argmin(t[t>mid])]
    l1,p1,l2,p2=map(radians,[x[i],y[i],x[j],y[j]])
    dist = 2*6371008.8*asin(sqrt(sin((p1-p2)/2)**2+cos(p1)*cos(p2)*sin((l1-l2)/2)**2))
    return {"raw_nominal_center_s_before_and_after_profile": [float(mid-t[i]),float(t[j]-mid)],
            "profile_bracket_span_s": float(t[j]-t[i]),
            "separation_between_profile_fixes_m_spherical": dist,
            "processed_profile_interpolation_used": False}


def near_miss_raw_admission():
    stem = "S1A_IW_RAW__0SDV_20240918T163651_20240918T163723_055722_06CE41_1C24"
    b, source = fetch(CMR,100_000,params={"provider":"ASF","producer_granule_id":stem,"page_size":2})
    item, = [i for i in json.loads(b)["items"] if i["umm"]["GranuleUR"] == stem+"-RAW"]
    asf, = [x["URL"] for x in item["umm"]["RelatedUrls"] if x["Type"]=="GET DATA"]
    s3, = [x["URL"] for x in item["umm"]["RelatedUrls"] if x["Type"]=="GET DATA VIA DIRECT ACCESS"]
    path = urlsplit(s3)
    regional = "https://"+path.netloc+".s3.us-west-2.amazonaws.com"+path.path
    root = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"
    sample = lambda band: root+f"s1a-iw-raw-s-{band}-20240918t163651-20240918t163723-055722-06ce41.zarr"
    redirect = lambda url: url.replace("datapool.asf", "sentinel1.asf")
    runs = {"ASF_catalog_http": asf, "ASF_current_host": redirect(asf), "ASF_regional_S3": regional,
            "RFInject_VV":sample("vv"),"RFInject_VH":sample("vh")}
    def ranged(job):
        n, u = job
        with requests.get(u,headers={"Range":"bytes=0-15","Accept-Encoding":"identity"},
                          allow_redirects=False,timeout=(10,18),auth=lambda r:r,stream=True) as r:
            message = r.raw.read(512)
            assert not message.startswith(b"PK") or r.status_code==206
            x = urlsplit(r.headers.get("Location",""))
            return n, {"url":u,"http":r.status_code,"metadata_or_error_bytes":len(message),
                       "redirect_origin":x.netloc or None,
                       "strict_zip_range_received": r.status_code == 206 and message.startswith(b"PK"),
                       "empty_listing": message==b"[]" if n.startswith("RFInject") else None}
    with ThreadPoolExecutor(max_workers=5) as pool:
        paths = dict(pool.map(ranged, runs.items()))
    assert not any(r["strict_zip_range_received"] for r in paths.values())
    return {"official_RAW_catalog":source,"catalog_concept":item["meta"]["concept-id"],
            "anonymous_prefix_checks":paths,"raw_signal_admitted":False}

def hydro(catalogue):
    lookup = runpy.run_path(str(PUBLIC / "pangaea_northern_civil_navigation_join" / "probe.py"))
    parents, inventory = lookup["ordinary_parents"](catalogue)
    area = box(11, 53, 24, 58)
    parents = {k:v for k,v in parents.items() if v[2].intersects(area)}
    data, receipt = fetch(HYDRO_URL + "contents.html", 450_000)
    names = sorted(set(re.findall(r"IOPAN_(B\d{4}[a-z]?)\.nc", data.decode())))
    assert len(names) == 96
    key = lambda d: "B" + d.strftime("%m%y")
    need = [n for n in names if n[:5] in {key(s) for s, _, _ in parents.values()}]
    nearby = ["B0523", "B0923", "B0924", "B1223"]
    assert set(nearby) <= set(names)
    attrs, time_receipt = fetch(HYDRO_URL + "IOPAN_B0924.nc.das", 10_000)
    assert 'String units "seconds since 1970-01-01 00:00:00 UTC";' in attrs.decode()
    with ThreadPoolExecutor(max_workers=6) as pool:
        decoded = list(pool.map(read_hydro, sorted(set(need+nearby))))
        reversed_lookup = dict(pool.map(cross_query, decoded))
    series = {name: (t, x, y) for name, (t,x,y), _ in decoded}
    comparison = {}
    for name, (s, e, a) in parents.items():
        entries = [n for n in need if n[:5] == key(s)]
        possible = [n for n in nearby if n[3:5] == s.strftime("%y")]
        require = sorted(set(entries + possible))
        info = {}
        for item in require:
            t, x, y = series[item]
            inside = np.array([a.covers(Point(u,v)) for u,v in zip(x,y)])
            dt = np.maximum(np.maximum(s.timestamp()-t,t-e.timestamp()),0)
            lo = moments(s.date().isoformat()+"T00:00:00Z").timestamp()
            info[item] = {"position_rows_inside_ordinary_polygon": int(inside.sum()),
                          "date_and_polygon": int((inside & (t>=lo) & (t<lo+86400)).sum()),
                          "minimum_offset_in_ordinary_polygon_s": float(dt[inside].min()) if inside.any() else None,
                          "inside_both_at_window_padding_s": {str(q):int((inside & (dt<=q)).sum()) for q in GATES}}
        comparison[name] = {"nominal_geometry_month_profile_tables": entries,
                            "supplemental_same_year_nearby_month_tables": sorted(possible), "results": info}
    return {"index_response": receipt, "profile_time_units_response": time_receipt,
            "source_collection_size": len(names), "regional_ordinary_parent_count": len(parents),
            "qualified_month_profile_table_count": len(need),
            "ordinary_catalogue_hashes": inventory,
            "tables": {n: s for n, _, s in decoded}, "comparisons": comparison,
            "reverse_full_catalogue_screen":reversed_lookup,
            "B0924_profile_bracket":bracketing_0924(next(p for p in decoded if p[0]=="B0924"))}


def group_geometries():
    body = json.loads((PUBLIC/"baltic_5996_two_group_blind"/"prelock.json").read_bytes())
    path = PUBLIC/"baltic_5996_cmems_ferrybox"/"read_cmems_ferrybox.py"
    source = runpy.run_path(str(path))
    result = {}
    for g, x in body["groups"].items():
        a, b = map(moments, x["group_public_footprint_time_utc"])
        _, (geometry, _) = source["sender_geometry"]((int(g), x["catalog_concept"]))
        result[g] = (a,b, geometry)
    return result


def run(catalogue):
    groups = group_geometries()
    jobs = {"port_log":(source_port,()), "arctic_log":(source_cruise,(groups,)),
            "casualty_report":(source_incident,()), "case_cmr":(cmr_case,(CASE,)),
            "case_cmr_same_day":(cmr_case,(DAY,)), "case_cdse":(cdse_case,(CASE,)),
            "case_cdse_same_day":(cdse_case,(DAY,)), "hydro_profiles":(hydro,(catalogue,)),
            "near_miss_RAW_admission":(near_miss_raw_admission,()),
            "third_party_target":(source_ais,("219029785",("2025-07-24T00:00:00Z","2025-07-25T00:00:00Z"))),
            "third_party_Danish_positive":(source_ais,("219423000",("2025-10-01T04:55:00Z","2025-10-01T05:05:00Z")))}
    with ThreadPoolExecutor(max_workers=7) as pool:
        admitted = {name:pool.submit(fn,*args) for name, (fn,args) in jobs.items()}
        results = {name:result.result() for name,result in admitted.items()}
    assert not results["case_cmr"]["independent_l0_parents"] and not results["case_cdse"]["independent_l0_parents"]
    assert results["case_cmr_same_day"]["independent_l0_parents"]
    if results["third_party_Danish_positive"]["positions"] <= 0:
        raise ValueError("The archive positive control supplied no actual positions")
    hydro_matches = sum(d["inside_both_at_window_padding_s"]["180"]
                        for c in results["hydro_profiles"]["comparisons"].values()
                        for d in c["results"].values())
    reports = results["arctic_log"]["burst_join"]
    assert not any(x["positions_inside_nominal_burst_and_180s"] for x in reports.values())
    reverse_matches = sum(x["synced"]["180"] for a in results["hydro_profiles"]["reverse_full_catalogue_screen"].values()
                          for x in a["inside_actual_product_polygon"].values())
    if results["third_party_target"]["positions"] or hydro_matches or reverse_matches:
        raise ValueError("New contemporary positions require separate reference qualification")
    results["qualification"] = {"additional_ship_ground_truth": 0, "new_scoreable_area_km2": 0,
                                "per_ship_rows_or_sensor_data_saved": False,
                                "official_confirmation_scored": False}
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue", type=Path)
    parser.add_argument("--output", type=Path, default=HERE/"receipt.json")
    cfg = parser.parse_args()
    results = run(cfg.ordinary_catalogue)
    with cfg.output.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(results, indent=2, sort_keys=True, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

