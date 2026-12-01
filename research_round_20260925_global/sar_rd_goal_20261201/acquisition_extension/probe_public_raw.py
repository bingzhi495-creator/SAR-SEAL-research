"""Check public validation scene inventory, Level-0 catalogue records and 16-byte reads."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acquire_positive import PublicSession
from audit_source_coverage import SOURCES
from build_source_event_map import collapse


CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE = "https://download.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CONTROL = "https://sar-mpc.eu/files/S1A_RAW_Decoding_sample_20200608.zip"


def read_metadata(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES[path.name][1]:
        raise ValueError("Pinned public metadata digest differs")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def select_scenes(meta, exclusions):
    native = json.loads(exclusions.read_text())
    excluded = {s["acquisition"] for role in native["roles"].values() for s in role["positive"]["groups"]}
    baseline_orbits = {(p[:3], p.split("_")[7]) for p in excluded}
    baseline_dates = {p.split("_")[5][:8] for p in excluded}
    products = {r["SLC_product_identifier"] for r in read_metadata(meta/"mapping.csv") if r["DATA_PARTITION"] == "validation"}
    eligible = sorted(products - excluded)
    distinct = [p for p in eligible if (p[:3], p.split("_")[7]) not in baseline_orbits and p.split("_")[5][:8] not in baseline_dates]
    if len(excluded) != 15 or not excluded <= products:
        raise ValueError("Unexpected source split")
    orbit_groups = defaultdict(list)
    for product in distinct:
        satellite, orbit = product[:3], product.split("_")[7]
        orbit_groups[satellite + "_" + orbit].append(product)
    choices = [next(p for p in distinct if p.startswith(m)) for m in ("S1A", "S1B")]
    grouped = {p: defaultdict(list) for p in choices}
    for row in read_metadata(meta/"SLCvalidation.csv"):
        scene = row["SLC_product_identifier"]
        if scene in grouped:
            grouped[scene][row["detect_id"]].append(row)
    counts = {}
    for scene, objects in grouped.items():
        roles = Counter()
        for rows in objects.values():
            event, _ = collapse(rows)
            if event["is_vessel"] is not None and event["confidence"] in ("HIGH", "MEDIUM"):
                category = "vessel" if event["is_vessel"] else "nonship"
                roles[category + "_" + event["confidence"]] += 1
        counts[scene] = dict(distinct_source_events=len(objects), adjudicated_source_categories=dict(roles))
    return counts, dict(public_validation_products=len(products), existing=len(excluded),
                        additional_product_ids=len(eligible), additional_without_shared_date_or_orbit=len(distinct),
                        candidate_orbits=len(orbit_groups), candidate_utc_dates=len({p.split("_")[5][:8] for p in distinct}),
                        queue_grouped_by_orbit=dict(orbit_groups))


def head_range(url):
    """Stream mode closes even an ignored HTTP Range before an archive can transfer."""
    with PublicSession() as public:
        with public.get(url, headers={"Range": "bytes=0-15", "Accept-Encoding": "identity"},
                        stream=True, timeout=(12, 28)) as response:
            hops = [{"status": x.status_code, "host": urlparse(x.url).hostname} for x in [*response.history, response]]
            extent = response.headers.get("Content-Range", "")
            verified_type = None
            if response.status_code == 206 and re.fullmatch(r"bytes 0-15/\d+", extent):
                prefix = response.raw.read(16)
                if len(prefix) == 16 and prefix.startswith(b"PK\x03\x04"):
                    verified_type = "ZIP"
                elif len(prefix) == 16 and prefix[12:16] == bytes.fromhex("352ef853"):
                    verified_type = "Sentinel-1 SAR packet"
            return dict(http=hops, content_type=response.headers.get("Content-Type"), content_range=extent or None,
                        verified_header_type=verified_type)


def utc(text):
    return datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def iso(dt):
    return dt.isoformat().replace("+00:00", "Z")


def check(scene):
    parts = scene.split("_")
    start, end = [utc(v) for v in parts[5:7]]
    lower, upper = iso(start - timedelta(seconds=45)), iso(end + timedelta(seconds=45))
    mission = f"SENTINEL-1{scene[2]}"
    with PublicSession() as public:
        cmr = public.get(CMR, params={"short_name": mission + "_RAW", "temporal": lower + "," + upper, "page_size": 100}, timeout=30)
        cmr.raise_for_status()
        nasa = {v["title"].removesuffix("-RAW"): v for v in cmr.json()["feed"]["entry"]}
        params = {"$filter": (f"startswith(Name,'{scene[:3]}_IW_RAW') and ContentDate/Start le {upper} "
                              f"and ContentDate/End ge {lower}"), "$select": "Id,Name,Online,ContentLength,ContentDate,S3Path", "$top": 100}
        cdse = public.get(CATALOGUE, params=params, timeout=30)
        cdse.raise_for_status()
        matched = []
        for item in cdse.json()["value"]:
            name = item["Name"].removesuffix(".SAFE")
            code = name.split("_")
            overlaps = [datetime.fromisoformat(item["ContentDate"][t].replace("Z", "+00:00")) for t in ("Start", "End")]
            lo, hi = max(overlaps[0], start), min(overlaps[1], end)
            if hi > lo and code[:2] == parts[:2] and code[4].endswith("DV") and code[7:9] == parts[7:9]:
                matched.append((lo, hi, name, item))
        if not matched:
            raise ValueError("No matching real Level-0 catalogue entry")
        records = []
        for lo, hi, name, item in sorted(matched):
            remote = nasa[name]
            links = {x.get("rel", "").split("/")[-1]: x["href"] for x in remote["links"] if not x.get("inherited") and x["href"].endswith(".zip")}
            base = f"{CDSE}({item['Id']})"
            nodes = public.get(base + "/Nodes", timeout=30)
            nodes.raise_for_status()
            root, = nodes.json()["result"]
            node = root
            node_url = base + "/Nodes(" + root["Name"] + ")/$value"
            if root["ChildrenNumber"]:
                listing = public.get(root["Nodes"]["uri"], timeout=30)
                listing.raise_for_status()
                node = next(v for v in listing.json()["result"] if re.fullmatch(r".*-vh-[0-9a-ft-]+\.dat", v["Name"], re.I))
                node_url = root["Nodes"]["uri"] + "(" + node["Name"] + ")/$value"
            cloud = urlparse(links["s3#"])
            targets = {"cdse_product": base + "/$value", "cdse_catalogued_node": node_url,
                       "asf_archive": links["data#"], "cmr_advertised_s3": f"https://{cloud.netloc}.s3.us-west-2.amazonaws.com{cloud.path}"}
            if item.get("S3Path") and root["ChildrenNumber"]:
                targets["cdse_advertised_s3_measurement"] = "https://eodata.dataspace.copernicus.eu" + item["S3Path"] + "/" + node["Name"]
            with ThreadPoolExecutor(max_workers=len(targets)) as workers:
                attempts = dict(zip(targets, workers.map(head_range, targets.values())))
            records.append(dict(raw_product=name, cmr_concept_id=remote["id"], cdse_uuid=item["Id"],
                                cdse_online=item["Online"], catalogued_bytes=item["ContentLength"], date_overlap_s=(hi-lo).total_seconds(),
                                cdse_nodes_http=nodes.status_code, node_type="ZIP" if node["Name"].endswith(".zip") else "VH measurement",
                                metadata_node_bytes=node["ContentLength"],
                                anonymous_range_probes=attempts))
    coverage, cursor = 0., start
    for lo, hi, _, _ in sorted(matched):
        coverage += max(0., (hi - max(lo, cursor)).total_seconds())
        cursor = max(cursor, hi)
    return dict(slc_product=scene, nominal_slc_duration_s=(end-start).total_seconds(),
                matching_l0_time_union_s=round(coverage, 3), cmr_http=cmr.status_code, cdse_http=cdse.status_code,
                scope="mission, IW, DV, absolute orbit, datatake and positive interval overlap; pulse-to-SLC provenance pending",
                raw_candidates=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--native-admission", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chosen, inventory = select_scenes(args.metadata, args.native_admission)
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = list(pool.map(check, chosen))
    for result in checks:
        result.update(chosen[result["slc_product"]])
    control = {"url": CONTROL, "role": "provider decoding example; no independently matched vessel annotation", **head_range(CONTROL)}
    summary = dict(utc_observed=iso(datetime.now(timezone.utc)), inventory=inventory,
                   selection="earliest eligible UTC date independently in S1A and S1B; no shared UTC date or absolute orbit with existing scenes",
                   labels_scope="deduplicated full upstream SARFish scene, before pulse or sea-mask admission", range_requested="bytes=0-15",
                   additional_validation=checks, unrelated_range_control=control)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
