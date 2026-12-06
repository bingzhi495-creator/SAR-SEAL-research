"""Intersect measured focused-image masks with the exact historical swept RD windows."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import RegularGridInterpolator


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
FOCUS = PUBLIC / "baltic_44a7_focused_blind_corpus"
BASE = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
PRODUCT = {
    "103D": "S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D",
    "E717": "S1A_IW_GRDH_1SDV_20241026T050816_20241026T050841_056269_06E3F0_E717",
}
IDS = {1: "G3275916855-ASF", 4: "G3275916926-ASF"}
EPOCH = datetime(2024, 10, 26, 5, 9, tzinfo=timezone.utc)
STEP = 250
PIXELS = 20
AREA = (STEP / PIXELS) ** 2 / 1e6


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def seconds(text):
    return (datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=timezone.utc)
            - EPOCH).total_seconds()


def get(url, cap, params=None):
    response = None
    for attempt in range(2):
        try:
            with requests.get(url, params=params, headers={"Accept-Encoding": "identity"}, stream=True,
                              auth=lambda req: req, timeout=(7, 18)) as response:
                response.raise_for_status()
                body = response.raw.read(cap + 1, decode_content=True)
            require(len(body) <= cap, "Official metadata exceeded its cap")
            return body, {"url": response.url, "status": response.status_code,
                          "bytes": len(body), "sha256": sha(body)}
        except requests.RequestException:
            if attempt or (response is not None and response.status_code < 500):
                raise
    raise RuntimeError("Metadata retrieval did not reach a terminal response")


def xml(body):
    root = ET.fromstring(body)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


def product_metadata(suffix, focus):
    former = load(FOCUS / "adjacent_annotation.json")["by_slice"][suffix]
    root_url = BASE + PRODUCT[suffix] + "/"
    raw, manifest_proof = get(root_url + "manifest.safe", 32_768)
    parent, = (node.get("name").rsplit("/", 1)[-1] for node in xml(raw).findall(".//resource")
               if node.get("role") == "Level-0 Product")
    require(parent == former["native_parent"]
            and manifest_proof["sha256"] == former["manifest_proof"]["sha256"],
            "GRD manifest identity changed")
    local_annotation = {}
    for pol in ("vv", "vh"):
        raw, proof = get(root_url + f"annotation/iw-{pol}.xml", 2_200_000)
        require(proof["sha256"] == former["annotation_proof"][pol]["sha256"],
                "Official annotation differs from the prior public read")
        annotation = xml(raw)
        base_fields = ((0, "firstAzimuthLine"), (1, "lastAzimuthLine"),
                       (2, "firstRangeSample"), (3, "lastRangeSample"))
        iw3, = (entry for entry in annotation.findall(".//swathMerge") if entry.findtext("swath") == "IW3")
        bounds = [tuple(int(rect.findtext(field)) for _, field in base_fields)
                  for rect in iw3.findall(".//swathBounds")]
        require(bool(bounds), "No official IW3 swath merge bounds")
        points = sorted((float(node.findtext("line")), float(node.findtext("pixel")),
                         float(node.findtext("longitude")), float(node.findtext("latitude")),
                         seconds(node.findtext("azimuthTime")))
                        for node in annotation.iter("geolocationGridPoint"))
        controls = np.asarray(points)
        rows, cols = [np.unique(controls[:, index]) for index in range(2)]
        geo = object.__new__(focus["Geolocation"])
        geo.to_ground = RegularGridInterpolator((rows, cols), controls[:, 2:4].reshape(len(rows), len(cols), 2),
                                                bounds_error=False, fill_value=np.nan)
        geo.to_image = focus["LinearNDInterpolator"](controls[:, 2:4], controls[:, :2])
        times = RegularGridInterpolator((rows, cols), controls[:, 4].reshape(len(rows), len(cols)),
                                        bounds_error=False, fill_value=np.nan)
        local_annotation[pol] = {"geo": geo, "times": times, "bounds": bounds, "proof": proof}
    return parent, manifest_proof, local_annotation


def burst_catalogue(group):
    data, proof = get(CMR, 16_000, {"concept_id": IDS[group]})
    item, = json.loads(data)["items"]
    g = item["umm"]
    links = {urlsplit(row["URL"]).path for row in g["RelatedUrls"]
             if row["URL"].endswith(".xml") and urlsplit(row["URL"]).hostname == "sentinel1-burst.asf.alaska.edu"}
    (link,) = links
    parts = link.strip("/").split("/")
    require(parts[1:3] == ["IW3", "VV"], "ASF XML path is not its IW3 VV product")
    return {"granule": g["GranuleUR"], "source_slc": parts[0], "source_slc_burst_index": parts[3][:-4],
            "catalogue_interval": g["TemporalExtent"]["RangeDateTime"], "receipt": proof}


def reconstruct(chart):
    cross = runpy.run_path(str(PUBLIC / "baltic_44a7_cross_group_alarm_union" / "study.py"))
    search = runpy.run_path(str(cross["G1"] / "study.py"))
    extension = runpy.run_path(str(cross["G4"] / "study.py"))
    prior = runpy.run_path(str(search["EARLIER"] / "study.py"))
    waves, plans, cells, both, receipts = cross["plan_sources"](
        search, extension, prior, {"LOS_SPEED": 6.0}, chart)
    by_cell = {}
    for group, choices in plans.items():
        domain = {key: row[0] for choice in choices for key, row in choice[1].items()}
        require(set(domain) == cells[group], "Rebuilt 64-pulse selection lacks a native measured cell")
        by_cell[group] = domain
    return by_cell, receipts, {group: values[2] for group, values in waves.items()}, len(both)


def raster_grid(tile, groups, exact, group):
    n = 16
    arr = np.full((n, n), -1, dtype=int)
    for x, y in groups[tile["key"]][str(group)]:
        cell = (tile["grid_x"] * n + x, tile["grid_y"] * n + y)
        if cell not in exact[group]:
            raise ValueError("A public measured group-mask cell differs from the rebuilt scan")
        arr[n - y - 1, x] = exact[group][cell]
    return arr.repeat(PIXELS, axis=0).repeat(PIXELS, axis=1).ravel()


def is_iw3(row_col, bounds):
    row, column = np.rint(row_col).T
    return np.logical_or.reduce([(row >= first) & (row <= last) & (column >= low) & (column <= high)
                                 for first, last, low, high in bounds])


def by_count(counter):
    return {key: {"pixels": int(value), "km2": int(value) * AREA} for key, value in sorted(counter.items())}


def focus_overlap(focus, geometry, group_mask, actual, native, kit, annotation, suffix):
    totals = {1: Counter(), 4: Counter()}
    for tile in geometry["lattice_tiles"]:
        key = tile["key"]
        mask, valid_count = kit[suffix + "/" + key]
        if not valid_count:
            continue
        valid = np.unpackbits(np.frombuffer(mask, dtype=np.uint8), bitorder="little").astype(bool)
        lonlat, wet = focus["ground_points"](geometry, tile)
        require(np.all(~valid | wet.ravel()), "Kit valid point is outside its registered wet cell")
        projected = {}
        for pol, values in annotation.items():
            image = values["geo"].points(lonlat[valid[wet.ravel()]])
            require(np.isfinite(image).all(), "The verified valid image mask cannot be reprojected")
            projected[pol] = (image, values["times"](image))
        fine_vv, clock_vv = projected["vv"]
        fine_vh, clock_vh = projected["vh"]
        vv = is_iw3(fine_vv, annotation["vv"]["bounds"])
        vh = is_iw3(fine_vh, annotation["vh"]["bounds"])
        joint_iw3 = vv & vh
        for group, state in native.items():
            start = raster_grid(tile, group_mask, actual, group)[valid]
            covered = start >= 0
            in_swath = covered & joint_iw3
            finite = np.isfinite(clock_vv) & np.isfinite(clock_vh)
            in_swath &= finite
            group_clock = covered & finite & (clock_vv >= state["t"][0]) & (clock_vv <= state["t"][-1])
            s = start[in_swath]
            vv_clock = clock_vv[in_swath]
            vh_clock = clock_vh[in_swath]
            first, last = state["t"][s], state["t"][s + 63]
            rank = state["q"]["rank"] * state["q"]["pri"]
            receive = (vv_clock >= first) & (vv_clock <= last)
            receive_vh = (vh_clock >= first) & (vh_clock <= last)
            transmit = (vv_clock >= first - rank) & (vv_clock <= last - rank)
            receive_midline = np.abs(vv_clock - (first + last) / 2)
            totals[group].update({
                "measured_spatial_and_image": covered.sum(),
                "measured_spatial_and_image_vv_iw3": (covered & vv).sum(),
                "measured_spatial_and_image_both_iw3": (covered & joint_iw3).sum(),
                "measured_spatial_and_image_vv_zero_doppler_in_group_receive": group_clock.sum(),
                "same_window_receipt_vv_zero_doppler_and_both_iw3": receive.sum(),
                "same_window_receipt_vv_vh_zero_doppler_and_both_iw3": (receive & receive_vh).sum(),
                "same_window_transmit_vv_zero_doppler_and_both_iw3": transmit.sum(),
                "both_iw3_with_clock_within_100ms_selected_window_midpoint": (receive_midline <= .100).sum(),
            })
    return {group: by_count(value) for group, value in totals.items()}


def run(ocean, geometry_path, group_path, kit_path):
    focus = runpy.run_path(str(FOCUS / "study.py"))
    kit_validation = runpy.run_path(str(PUBLIC / "baltic_44a7_offline_blind_review" / "validate.py"))
    corpus_hash, kit = kit_validation["kit"](kit_path)
    geometry, group_mask = load(geometry_path), load(group_path)
    with ThreadPoolExecutor(5) as workers:
        meta = {source: workers.submit(product_metadata, source, focus) for source in PRODUCT}
        bursts = {group: workers.submit(burst_catalogue, group) for group in IDS}
        print("Replaying measured native scan geometry and selected window IDs", file=sys.stderr, flush=True)
        actual, scan_proofs, native, common = reconstruct(ocean)
        products = {source: future.result() for source, future in meta.items()}
        catalogue = {group: future.result() for group, future in bursts.items()}
    rebuilt = {group: {(tile["grid_x"] * 16 + x, tile["grid_y"] * 16 + y)
                       for tile in geometry["lattice_tiles"] for x, y in group_mask[tile["key"]][str(group)]}
               for group in actual}
    require(all(set(actual[group]) == rebuilt[group] for group in actual),
            "Measured historical scan cells do not exactly match both published focused-scene masks")
    layer_details = {}
    for source, (parent, receipt, ann) in products.items():
        print(f"Intersecting verified focused mask and chosen native windows for {source}",
              file=sys.stderr, flush=True)
        layer_details[source] = {
            "raw_parent": parent, "manifest": receipt,
            "product_parent_is_44a7": parent.endswith("_44A7.SAFE"),
            "annotation": {p: {"proof": row["proof"], "iw3_merge_bounds": row["bounds"]}
                           for p, row in ann.items()},
            "intersection_by_44a7_measured_group": focus_overlap(
                focus, geometry, group_mask, actual, native, kit, ann, source),
        }
    return {
        "geometry_mask_sha256": sha(geometry_path.read_bytes()),
        "group_mask_sha256": sha(group_path.read_bytes()), "offline_corpus_sha256": corpus_hash,
        "native_window_plan": scan_proofs, "native_overlap_250_m_cells": common,
        "asf_catalogue": catalogue, "sources": layer_details,
        "clock_reference_utc": EPOCH.isoformat(),
        "receive_window_sample_counts": {group: len(set(domain.values())) for group, domain in actual.items()},
        "packet_rank_pri_s": {group: state["q"]["rank"] * state["q"]["pri"] for group, state in native.items()},
        "new_echo_measurement_bytes": 0, "ais_or_alarm_rows_read": 0, "formal_scoring_area_km2": 0,
    }


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("local_geometry", type=Path)
    cli.add_argument("local_group_masks", type=Path)
    cli.add_argument("offline_kit", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.ocean, args.local_geometry, args.local_group_masks, args.offline_kit),
                     indent=2, sort_keys=True, allow_nan=False))
