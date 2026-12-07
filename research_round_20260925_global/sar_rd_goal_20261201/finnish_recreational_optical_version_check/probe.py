"""Check whether the earlier Syke GeoPackage release adds independent acquisition times."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import requests


API = "https://zenodo.org/api/records/"
CONCEPT = "10046341"
EARLIER = "10046342"
LATEST = "15019034"
PRODUCT_PATTERN = re.compile(
    r"S2[AB]_MSIL1C_\d{8}T\d{6}_N\d+_R\d+_T\w+_\d{8}T\d{6}"
)


def get(url, limit):
    with requests.get(url, stream=True, auth=lambda request: request,
                      timeout=(8, 19), headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        data = response.raw.read(limit + 1, decode_content=True)
        record = {"status": response.status_code, "bytes": len(data), "url": response.url,
                  "sha256": hashlib.sha256(data).hexdigest()}
    if len(data) > limit:
        raise ValueError(f"Public read exceeded limit of {limit} bytes")
    return data, record


def product_keys(version):
    return set(PRODUCT_PATTERN.findall(version["metadata"]["description"]))


def physical_keys(products):
    fields = [product.split("_") for product in products]
    return {(part[0], part[2], part[4], part[5]) for part in fields}


def quote_identifier(table):
    return '"' + table.replace('"', '""') + '"'


def inspect_file(item, scratch):
    data, response = get(item["links"]["self"], item["size"])
    if response["bytes"] != item["size"] or f"md5:{hashlib.md5(data).hexdigest()}" != item["checksum"]:
        raise ValueError("GeoPackage does not match archive metadata")
    path = scratch / item["key"]
    path.write_bytes(data)
    layers = {}
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as connection:
        for table, kind, srs in connection.execute(
            "SELECT table_name, data_type, srs_id FROM gpkg_contents ORDER BY table_name"
        ):
            count = connection.execute(f"SELECT COUNT(*) FROM {quote_identifier(table)}").fetchone()[0]
            layers[table] = {"data_type": kind, "rows": count, "epsg_or_srs_id": srs}
    path.unlink()
    return item["key"], {"transfer": response, "layers": layers}


def main(output, previous):
    with ThreadPoolExecutor(max_workers=3) as pool:
        concept = pool.submit(get, API + CONCEPT, 60_000)
        earlier = pool.submit(get, API + EARLIER, 60_000)
        versions = pool.submit(get, API + LATEST + "/versions", 85_000)
        concept_data, latest_response = concept.result()
        earlier_data, earlier_response = earlier.result()
        versions_data, versions_response = versions.result()
    old = json.loads(earlier_data)
    recent = json.loads(concept_data)
    version_ids = sorted(v["id"] for v in json.loads(versions_data)["hits"]["hits"])
    if (old["id"], recent["id"], version_ids) != (int(EARLIER), int(LATEST), [int(EARLIER), int(LATEST)]):
        raise ValueError("Official version lineage has changed")
    old_products = product_keys(old)
    recent_products = product_keys(recent)
    old_acquisitions = physical_keys(old_products)
    recent_acquisitions = physical_keys(recent_products)
    old_files = {item["key"]: item for item in old["files"]}
    new_files = {item["key"]: item for item in recent["files"]}
    if set(old_files) != set(new_files) or sum(f["size"] for f in old_files.values()) > 2_500_000:
        raise ValueError("Official older files differ from the bounded release manifest")
    with TemporaryDirectory(prefix="syke_optical_v1_") as location:
        scratch = Path(location)
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(inspect_file, entry, scratch) for entry in old_files.values()]
            files = dict(future.result() for future in futures)
    prior = json.loads(previous.read_text(encoding="utf-8"))
    new_feature_file_layers = prior["sources_by_tile"]
    old_feature_layers = {(name, layer): info["rows"] for name, rec in files.items()
                          for layer, info in rec["layers"].items() if info["data_type"] == "features"}
    new_feature_layers = {(name, layer): count for name, rec in new_feature_file_layers.items()
                          for layer, count in rec["layers"].items()}
    result = {
        "source_versions": {"concept": int(CONCEPT), "older": int(EARLIER), "latest": recent["id"],
                            "published_version_ids": version_ids,
                            "older_license": old["metadata"]["license"]["id"],
                            "latest_license": recent["metadata"]["license"]["id"]},
        "json_responses": {"older": earlier_response, "resolved_concept": latest_response,
                           "versions": versions_response},
        "earlier_files": files,
        "total_earlier_gpkg_payload_bytes": sum(item["size"] for item in old_files.values()),
        "same_name_changed_file_checksum_count": sum(
            old_files[name]["checksum"] != new_files[name]["checksum"] for name in old_files),
        "product_presence": {"older_count": len(old_products), "latest_count": len(recent_products),
                             "older_only": sorted(old_products - recent_products),
                             "latest_only": sorted(recent_products - old_products)},
        "physical_presence": {"key": ["satellite", "sensing_clock_utc", "relative_orbit", "MGRS_tile"],
                              "earlier_count": len(old_acquisitions), "latest_count": len(recent_acquisitions),
                              "earlier_only": sorted(old_acquisitions - recent_acquisitions),
                              "latest_only": sorted(recent_acquisitions - old_acquisitions)},
        "feature_presence": {"earlier_feature_layers": len(old_feature_layers),
                             "latest_feature_layers": len(new_feature_layers),
                             "earlier_declared_crs": sorted({info["epsg_or_srs_id"] for entry in files.values()
                                                            for info in entry["layers"].values()}),
                             "earlier_only_tile_date_layers": sorted(old_feature_layers.keys() - new_feature_layers.keys()),
                             "latest_only_tile_date_layers": sorted(new_feature_layers.keys() - old_feature_layers.keys()),
                             "earlier_feature_rows": sum(old_feature_layers.values()),
                             "latest_feature_rows": sum(new_feature_layers.values()),
                             "common_tile_dates_with_count_changes": sum(
                                 old_feature_layers[k] != new_feature_layers[k]
                                 for k in old_feature_layers.keys() & new_feature_layers.keys())},
        "prior_full_release_receipt": str(previous.name),
        "prior_native_pair_comparisons": prior["product_pairs_compared"],
        "prior_native_simultaneous_geographic_pairs": prior["simultaneous_positive_area_matches"],
        "latest_superset_sufficient_for_older_screen": bool(
            old_acquisitions and old_acquisitions <= recent_acquisitions
            and old_feature_layers.keys() <= new_feature_layers.keys()),
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "earlier_files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--out", type=Path, required=True)
    arguments.add_argument("--previous", type=Path, required=True)
    args = arguments.parse_args()
    main(args.out, args.previous)
