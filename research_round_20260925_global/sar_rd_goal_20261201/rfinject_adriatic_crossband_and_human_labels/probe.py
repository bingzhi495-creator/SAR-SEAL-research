"""Recheck public SAOCOM archive metadata and published vessel label catalogues."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from time import sleep
from xml.etree import ElementTree

from bs4 import BeautifulSoup
from pyproj import Transformer
import requests
import shapely
from shapely.geometry import mapping, shape
from shapely.ops import transform


SOURCE = Path(__file__).resolve().parent.parent / "sarfish_holdout_honduras_reference" / "probe.py"
CONAE = "https://catalog.saocom.conae.gov.ar/api/catalog/"
WFS = "https://geoservicios2.conae.gov.ar/geoserver/SAOCOM/ows"
CYCLES = {"E642": "18_2022-09-30_2022-10-15", "44A7": "19_2024-10-15_2024-10-30",
          "5996": "13_2025-07-12_2025-07-27"}
PAGES = {
    "finland_release": "https://zenodo.org/records/10046342",
    "finland_author_table": "https://mayrajeo.github.io/ship-detection/dataset_conversion.html",
    "mamms_access": "https://zenodo.org/records/17979190",
    "coast_conference": "https://iafastro.directory/iac/paper/id/74577/summary/",
    "asi_public_catalogue": "https://www.asi.it/en/earth-science/saocom/",
}
CAP = 450_000
PAD = timedelta(seconds=180)
AREA = Transformer.from_crs(4326, 6933, always_xy=True).transform
IMAGE = re.compile(r"(S2[AB])_MSIL1C_(\d{8}T\d{6})_N\d{4}_R\d{3}_(T\d{2}[A-Z]{3})_\d{8}T\d{6}")


def get(url, params=None):
    for attempt in range(3):
        try:
            with requests.get(url, params=params, stream=True, auth=lambda request: request,
                              timeout=(7, 16), headers={"Accept-Encoding": "identity"}) as resp:
                resp.raise_for_status()
                body = resp.raw.read(CAP + 1, decode_content=True)
                if len(body) > CAP:
                    raise ValueError("source response exceeded cap")
                return body, dict(http=resp.status_code, bytes=len(body), sha256=sha256(body).hexdigest())
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def iso(moment):
    return moment.isoformat().replace("+00:00", "Z")


def predicate(field, op, value):
    return {"field": field, "op": op, "value": value}


def archive(criteria):
    raw, receipt = get(CONAE, {"limit": 25, "offset": 0, "q": json.dumps(criteria, separators=(",", ":"))})
    doc = json.loads(raw)
    if doc["count"] != len(doc["results"]) or len(doc["results"]) >= 25 or doc["offset"]:
        raise ValueError("unexpected incomplete catalogue response")
    return doc["results"], receipt


def query(geom, first, last):
    return archive([predicate("frameStartTime", "le", iso(last)), predicate("frameEndTime", "ge", iso(first)),
                    predicate("geom", "intersects", mapping(geom.envelope))])


def area(geom):
    return round(transform(AREA, geom).area / 1e6, 6)


def archived_item(entry, parent, ocean, first, last):
    raw, receipt = get(CONAE + str(entry["id"]) + "/")
    item = json.loads(raw)
    if (item["productId"], item["frameStartTime"]) != (entry["productId"], entry["frameStartTime"]):
        raise ValueError("product listing and details differ")
    geom = shapely.make_valid(shape(item["geom"]))
    exact = parent.intersection(geom)
    start = utc(item["frameStartTime"])
    stop = utc(item["frameEndTime"])
    return dict(id=item["id"], product=item["productId"], platform=item["platform"],
                frame_first=iso(start), frame_last=iso(stop), mode=item["acquisitionMode"],
                search_allowed=item["areaPermissions"]["search"],
                anonymous_download_allowed=item["areaPermissions"]["download"],
                parent_overlap_km2=area(exact), ocean_overlap_km2=area(exact.intersection(ocean)),
                seconds_from_s1=max(0., (first-stop).total_seconds(), (start-last).total_seconds()),
                acquisition_dedup_key=[item["platform"], item["frameStartTime"], item["frameEndTime"],
                                       item["path"], item["row"]],
                footprint_geojson=mapping(geom), receipt=receipt)


def case(name, parent, ocean, first, last):
    out = {"radar_product": name, "radar_bbox": list(parent.bounds),
           "radar_first": iso(first), "radar_last": iso(last)}
    start = first.replace(hour=0, minute=0, second=0)
    end = start.replace(hour=23, minute=59, second=59, microsecond=999999)
    day, day_receipt = query(parent, start, end)
    strict, strict_receipt = query(parent, first, last)
    wide, wide_receipt = query(parent, first-PAD, last+PAD)
    out.update(day=dict(hits=len(day), receipt=day_receipt), strict=dict(hits=len(strict), receipt=strict_receipt),
               plus_minus_180s=dict(hits=len(wide), receipt=wide_receipt),
               entries=[archived_item(entry, parent, ocean, first, last) for entry in day])
    return name[-4:], out


def cycle(case_name, bbox, registered):
    wfs_type = "SAOCOM:Ciclo_" + CYCLES[case_name]
    if wfs_type not in registered:
        raise ValueError("planned cycle missing from official capability index")
    common = dict(service="WFS", version="2.0.0", request="GetFeature", typeNames=wfs_type,
                  outputFormat="application/json", srsName="CRS:84", count=2)
    global_raw, global_receipt = get(WFS, {**common, "count": 1})
    global_doc = json.loads(global_raw)
    known, = global_doc["features"]
    known_box = shape(known["geometry"]).bounds
    def checked(bounds):
        result, receipt = get(WFS, {**common, "bbox": ",".join(map(str, bounds))+",CRS:84"})
        return json.loads(result), receipt
    control, control_receipt = checked(known_box)
    if not control["numberMatched"]:
        raise ValueError("WFS geographic positive control failed")
    scoped, scoped_receipt = checked(bbox)
    if scoped["numberMatched"] != len(scoped["features"]):
        raise ValueError("WFS geographic exact check would need pagination")
    return dict(layer=wfs_type, global_cycle_plans=global_doc["numberMatched"], global_receipt=global_receipt,
                bbox_returned=scoped["numberMatched"], bbox_receipt=scoped_receipt,
                known_plan_bbox_hits=control["numberMatched"], known_plan_bbox_receipt=control_receipt)


def check_sources(all_parents, context):
    result = {}
    for key, url in PAGES.items():
        raw, receipt = get(url)
        page = BeautifulSoup(raw, "html.parser")
        result[key] = dict(receipt=receipt, url=url)
        text = page.get_text(" ", strip=True)
        if key.startswith("finland"):
            rows = {fields.groups() for table in page.find_all("table") for row in table.find_all("tr")
                    for fields in IMAGE.finditer(row.get_text(" ", strip=True))}
            if not rows:
                raise ValueError("missing Finnish source rows")
            result[key].update(acquisitions=[dict(platform=p, time=t, tile=i) for p, t, i in sorted(rows)])
        if key == "mamms_access":
            result[key].update(anonymous_files_restricted="files are restricted" in text.lower(),
                               use_agreement="Dataset Access Requirement" in text)
        if key == "coast_conference":
            result[key].update(mentioned_15_minutes="15 minutes" in text)
        if key == "asi_public_catalogue":
            result[key].update(published_catalogues=sorted({link["href"] for link in page.find_all("a", href=True)
                                                            if "catalog-download-" in link["href"]}))
    all_images = {(x["platform"],x["time"],x["tile"]) for key in ("finland_release", "finland_author_table")
                  for x in result[key]["acquisitions"]}
    moments = {context["utc"](t) for _, t, _ in all_images}
    count_days = count_pad = 0
    for name in all_parents:
        _, a, b = context["parse"](name)
        first, last = context["utc"](a), context["utc"](b)
        count_days += sum(t.date() == first.date() for t in moments)
        count_pad += sum(first-PAD <= t <= last+PAD for t in moments)
    return dict(pages=result, finland_unique_images=len(all_images), finland_distinct_utc_times=len(moments),
                finland_same_day_matches_all_145=count_days, finland_pad_matches_all_145=count_pad,
                finland_first_utc=iso(min(moments)), finland_last_utc=iso(max(moments)))


def go(cache):
    context = runpy.run_path(str(SOURCE))
    all_parents = context["registry"](cache)
    ocean_doc = json.loads((cache / "ocean.json").read_bytes())
    ocean = shapely.make_valid(shapely.make_valid(shape(ocean_doc["features"][0]["geometry"])).simplify(
        .025, preserve_topology=True))
    primary = []
    for name, geom in all_parents.items():
        if name[-4:] in CYCLES:
            _, a, b = context["parse"](name)
            primary.append((name, geom, ocean, context["utc"](a), context["utc"](b)))
    with ThreadPoolExecutor(5) as pool:
        sources = pool.submit(check_sources, all_parents, context)
        queries = [pool.submit(case, *scene) for scene in primary]
        raw, wfs_receipt = get(WFS, dict(service="WFS", version="2.0.0", request="GetCapabilities"))
        registered = {x.text for x in ElementTree.fromstring(raw).findall(".//{*}FeatureType/{*}Name")}
        plans = {key: pool.submit(cycle, key, geom.bounds, registered) for key, geom in
                 ((scene[0][-4:], scene[1]) for scene in primary)}
        cases = dict(task.result() for task in queries)
        plans = {key: task.result() for key, task in plans.items()}
        pages = sources.result()
    control, control_receipt = archive([predicate("productId", "eq", "EOL1ASARSAO1A5582221")])
    negative, negative_receipt = query(primary[0][1], utc("1990-01-01T00:00:00Z"), utc("1990-01-01T00:05:00Z"))
    if len(control) != 1 or negative:
        raise ValueError("catalogue controls failed")
    return dict(ordinary_parent_count=len(all_parents), saocom_archived_products=cases,
                archive_controls=dict(known=control[0]["productId"], known_receipt=control_receipt,
                                      impossible_date_hits=len(negative), impossible_date_receipt=negative_receipt),
                saocom_plan_cycles=plans, wfs_capabilities_receipt=wfs_receipt, wfs_registered_cycles=len(registered),
                label_sources=pages, new_confirmed_ship_references=0, new_formal_water_km2=0, formal_score=False,
                image_bytes=0, radar_signal_bytes=0, source_label_objects_read=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = go(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    for key, case_result in result["saocom_archived_products"].items():
        print(key, [(k, case_result[k]["hits"]) for k in ("day", "strict", "plus_minus_180s")],
              [(i["product"], i["ocean_overlap_km2"], i["seconds_from_s1"]) for i in case_result["entries"]])
    print({k:v for k,v in result["label_sources"].items() if k != "pages"})


if __name__ == "__main__":
    main()