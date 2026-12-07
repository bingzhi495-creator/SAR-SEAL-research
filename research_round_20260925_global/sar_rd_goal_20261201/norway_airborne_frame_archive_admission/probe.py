"""Test publicly documented Norwegian orthophoto records against four native SAR footprints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path

import requests
from shapely.geometry import Polygon


METADATA = "https://tjenester.norgeibilder.no/rest/projectMetadata.ashx"
SELECTED = {"2BCB", "C7E5", "D14F", "6669"}
NEAREST = "Nordland 2021"
PORTS = {"Bronnoysund": (12.208, 65.474), "Rorvik": (11.236, 64.862), "Namsos": (11.49, 64.467)}
LIMIT = 1_500_000


def fetch(where=None, project=None):
    options = {"InputWKID": 4326, "OutputWKID": 4326, "OutputFormat": "GeoJSON",
               "ReturnMetadata": True, "ReturnGeometry": False}
    if where is not None:
        options["Coordinates"] = where
    if project is not None:
        options["Projects"] = project
    with requests.get(METADATA, params={"request": json.dumps(options)}, auth=lambda req: req,
                      stream=True, timeout=(8, 25), headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        body = response.raw.read(LIMIT + 1, decode_content=True)
        receipt = {"http_status": response.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest()}
    if len(body) > LIMIT:
        raise ValueError("Metadata exceeded fixed request budget")
    payload = json.loads(body)
    if not payload.get("Success") or payload.get("ErrorMessage"):
        raise ValueError("Norwegian archive did not report a successful query")
    entries = payload["ProjectMetadata"] or []
    if len({item["properties"]["prosjektnavn"] for item in entries}) != len(set(payload["ProjectList"] or [])):
        raise ValueError("Project-list names and metadata counts diverge")
    return entries, receipt


def catalogue(cache):
    wanted = {}
    for path in sorted(cache.glob("cmr[0-9]*.json")):
        for name, entry in json.loads(path.read_bytes()).items():
            suffix = name.rsplit("_", 1)[-1]
            if suffix in SELECTED:
                ring = max(entry["points"], key=len)
                geometry = Polygon(ring)
                if not geometry.is_valid or suffix in wanted:
                    raise ValueError("Invalid or duplicate CMR product footprint")
                wanted[suffix] = (name, geometry)
    if set(wanted) != SELECTED:
        raise ValueError("Missing the selected native RFInject source catalogues")
    return wanted


def scene(entry):
    name, nominal = entry
    start, stop = name.split("_")[5:7]
    sensing = datetime.strptime(start, "%Y%m%dT%H%M%S").date()
    coords = ";".join(f"{lon},{lat}" for lon, lat in nominal.exterior.coords)
    entries, receipt = fetch(where=coords)
    projects = [x["properties"] for x in entries]
    aircraft = [x for x in projects if x["ortofototype"] != "6" and "mosaikk" not in x["prosjektnavn"].lower()]
    dated = [(x, date.fromisoformat(x["fotodato_date"])) for x in aircraft if x.get("fotodato_date")]
    differences = [(x, d, (d - sensing).days) for x, d in dated]
    minimum = min(abs(offset) for _, _, offset in differences)
    candidates = [{"project": x["prosjektnavn"], "catalogue_photo_date": d.isoformat(), "day_gap": offset}
                  for x, d, offset in differences if abs(offset) == minimum]
    keys = Counter(name for x in projects for name in x)
    return {"raw_product": name, "nominal_start_utc": start, "nominal_stop_utc": stop,
            "whole_nominal_polygon_transfer": receipt, "all_project_records": len(projects),
            "agency_type_codes": dict(Counter(x["ortofototype"] for x in projects)),
            "excluded_satellite_or_named_mosaic_rows": len(projects) - len(aircraft),
            "non_satellite_with_photo_date": len(dated),
            "non_satellite_without_photo_date": len(aircraft) - len(dated),
            "photo_date_matches_radar_utc_day": sum(offset == 0 for _, _, offset in differences),
            "nearest_date_fields": candidates,
            "explicit_frame_id_key_rows": keys["bildenummer"],
            "explicit_frame_clock_fields": sorted(key for key in keys if "tid" in key and "foto" in key)}


def nearest_project():
    entries, receipt = fetch(project=NEAREST)
    item, = entries
    properties = item["properties"]
    by_port = {}
    for name, (lon, lat) in PORTS.items():
        data, metadata = fetch(where=f"{lon},{lat}", project=NEAREST)
        by_port[name] = {"matching_project_records": len(data), "transfer": metadata}
    return {"transfer": receipt, "project": properties["prosjektnavn"],
            "project_photo_date": properties["fotodato_date"], "date_value_has_seconds": "T" in properties["fotodato_date"],
            "returned_frame_id": bool(properties.get("bildenummer")),
            "port_anchor_queries": by_port}


def main(cache, output):
    sources = catalogue(cache)
    with ThreadPoolExecutor(max_workers=5) as pool:
        nearest = pool.submit(nearest_project)
        result = dict(zip(sources, pool.map(scene, sources.values())))
        detail = nearest.result()
    transfers = [scope["whole_nominal_polygon_transfer"]["bytes"] for scope in result.values()]
    transfers.extend([detail["transfer"]["bytes"], *(value["transfer"]["bytes"] for value in detail["port_anchor_queries"].values())])
    summary = {"public_metadata_endpoint": METADATA, "sites": result, "nearest_project_scope": detail,
               "total_metadata_bytes": sum(transfers), "network_queries_successful": len(transfers),
               "new_aircraft_frames_read": 0, "new_confirmed_contemporaneous_ship": 0,
               "new_formal_water_km2": 0}
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.cache, args.out)
