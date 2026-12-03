"""Register one public October burst route without looking at broadcast tracks."""
import argparse
import json
from math import atan2
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
GROUP = 10
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
QUERY = dict(dataset="SLC-BURST", processingLevel="BURST", platform="Sentinel-1A",
             absoluteOrbit=56269, start="2024-10-26T05:08:35Z", end="2024-10-26T05:09:13Z",
             output="geojson", maxResults=150)


def spherical_area(geometry):
    if geometry["type"] != "Polygon" or len(geometry["coordinates"]) != 1:
        raise ValueError("Expected one simple public nominal burst polygon")
    lon, lat = np.deg2rad(geometry["coordinates"][0]).T
    vectors = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    a = vectors[0]
    area = sum(2 * atan2(np.dot(a, np.cross(b, c)), 1 + np.dot(a, b) + np.dot(b, c) + np.dot(c, a))
               for b, c in zip(vectors[1:-1], vectors[2:], strict=True))
    return abs(area) * 6371.0071809**2


def measure():
    timing = json.loads((HERE / "timing_20241026.json").read_bytes())
    instance = next(row for row in timing["groups"] if row["index"] == GROUP)
    inventory = json.loads((HERE / "echo_inventory.json").read_bytes())
    costs = next(x for x in inventory["days"]["20241026"]["groups"] if x["index"] == GROUP)
    cap = 384 << 10
    with requests.get(ASF, params=QUERY, auth=lambda request: request, timeout=(6, 12),
                      allow_redirects=False, stream=True) as response:
        response.raise_for_status()
        payload = response.raw.read(cap + 1, decode_content=True)
    if len(payload) > cap:
        raise ValueError("ASF metadata exceeded the fixed byte cap")
    reply = json.loads(payload)["features"]
    matches = []
    for feature in reply:
        meta = feature["properties"]
        header = meta["burst"]
        if (meta["polarization"] == timing["polarization"] and header["subswath"] == instance["swath"]
                and header["relativeBurstID"] == instance["relative_burst_id"]
                and instance["slc_parent"].removesuffix(".SAFE") in meta["url"]):
            matches.append(feature)
    if len(matches) != 1:
        raise ValueError("The public focus parent did not match uniquely")
    match = matches[0]
    meta = match["properties"]
    return {
        "selection": "Median raw group among the seven previously declared October development groups",
        "group": instance["index"], "swath": instance["swath"], "polarization": timing["polarization"],
        "raw_product": timing["raw_product"], "first_utc": instance["first_utc"],
        "last_utc": instance["last_utc"], "full_group_midpoint_utc": instance["midpoint_utc"],
        "central_64_rows_start_inclusive_stop_exclusive": costs["central_64_rows_start_inclusive_stop_exclusive"],
        "clean_echo_central_64_full_fast_time_compressed_object_bytes":
            costs["central_64_full_fast_time_compressed_bytes"],
        "clean_echo_central_64_full_fast_time_object_count":
            costs["central_64_full_fast_time_chunk_objects"],
        "matched_slc_catalogue_id": meta["fileID"], "matched_slc_burst_index": meta["burst"]["burstIndex"],
        "matched_slc_waveform_asset": meta["url"], "matched_slc_asset_catalogue_bytes": int(meta["bytes"]),
        "nominal_slc_polygon_authalic_sphere_km2": spherical_area(match["geometry"]),
        "nominal_polygon_water_clipped": False,
        "actual_rd_common_water_area_km2": None,
        "metadata_bytes_received": len(payload),
        "raw_signal_bytes_read": 0, "ais_data_read": False, "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "october_narrow_route.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
