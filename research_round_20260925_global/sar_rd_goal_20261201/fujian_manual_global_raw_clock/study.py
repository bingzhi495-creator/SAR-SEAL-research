"""Extend the Fujian manual-optical audit to the global CDSE RAW catalogue."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

from shapely.geometry import shape


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREVIOUS = PUBLIC / "rfinject_full_optical_catalogue_join/fujian_manual.json"
METHOD = runpy.run_path(str(PUBLIC / "finnish_manual_optical_native_admission/screen_manual_optical.py"))
CDSE = METHOD["CDSE"]
FIGSHARE = "https://api.figshare.com/v2/articles/32113534"


def public_json(source, limit, params=None):
    body = METHOD["public_read"](source, limit, params)
    return json.loads(body), {"source": source, "bytes": len(body), "sha256": sha256(body).hexdigest()}


def study():
    previous = json.loads(PREVIOUS.read_bytes())
    fixed = {item["name"] + ".SAFE": item for item in previous["officially_located"]}
    if len(fixed) != 14 or previous["not_found_exact"] or previous["raw_known_parents"] != 145:
        raise ValueError("Expected the 14 official source products from the previous 145-parent audit")
    figshare, figshare_receipt = public_json(FIGSHARE, 60_000)
    suffixes = Counter(Path(obj["name"]).suffix.lower() for obj in figshare["files"])
    if figshare.get("id") != 32113534:
        raise ValueError("Unexpected public data record")

    params = {"$select": "Name,GeoFootprint,ContentDate", "$top": 30,
              "$filter": "Collection/Name eq 'SENTINEL-2' and Name in ("
                         + ",".join(repr(name) for name in sorted(fixed)) + ")"}
    response, optical_receipt = public_json(CDSE, 70_000, params)
    rows = sorted(response["value"], key=lambda row: row["Name"])
    if len(rows) != len(fixed) or {r["Name"] for r in rows} != set(fixed) or response.get("@odata.nextLink"):
        raise ValueError("Unexpected exact Sentinel-2 catalogue response")
    to_time = METHOD["optical_clock"]
    geometry = []
    for row in rows:
        name = row["Name"]
        start, stop = [to_time(row["ContentDate"][key]) for key in ("Start", "End")]
        if start != stop or [start, stop] != [to_time(v) for v in fixed[name]["time"]]:
            raise ValueError("Official optical time changed or no longer represents one catalogue clock")
        footprint = shape(row["GeoFootprint"])
        if not footprint.is_valid or footprint.is_empty:
            raise ValueError("Missing or malformed exact optical footprint")
        geometry.append({"product": name, "UTC": start.isoformat(),
                         "official_footprint_type": footprint.geom_type,
                         "official_footprint_envelope_WGS84": [round(v, 6) for v in footprint.bounds]})
    found = METHOD["screen_cdse_raw"](rows)
    label_files = [obj["name"] for obj in figshare["files"] if "ship_density_matrix" not in obj["name"]]
    return {"optical_source_products": geometry, "optical_catalogue_query": optical_receipt,
            "published_annotation_count_in_paper": 8123,
            "raw_parent_products_checked_previously": previous["raw_known_parents"],
            "pairs_checked_previously": len(rows) * previous["raw_known_parents"],
            "new_global_raw_query": found,
            "figshare": dict(figshare_receipt, files=len(figshare["files"]), file_extensions=dict(suffixes),
                            non_monthly_density_filenames=label_files, licence=figshare.get("license")),
            "optical_pixels_read": 0, "raw_science_bytes_read": 0, "downloaded_box_files": 0,
            "formal_scored_water_km2": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    outcome = study()
    args.receipt.write_text(json.dumps(outcome, indent=2, sort_keys=True, allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")
