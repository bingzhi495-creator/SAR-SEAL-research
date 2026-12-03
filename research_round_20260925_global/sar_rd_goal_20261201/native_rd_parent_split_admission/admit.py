"""Admit real same-acquisition SLC/native-RD windows from ordinary development sources."""

import argparse
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
import json
import pathlib
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.fft import fft
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree
import tifffile


HERE = pathlib.Path(__file__).resolve().parent
DAYS = ("20200407", "20200421", "20200511", "20200514", "20200630", "20200706",
        "20200719", "20200724", "20200824", "20200910")
GROUPS = {"fit": DAYS[:5], "calibration": DAYS[5:6], "acquisition_held_out": DAYS[6:]}
LENGTHS = (64, 128, 256)
HALF_RANGE = 16
ROLES = {0: "explicit_nonship", 1: "ship"}


def use_existing_source():
    path = HERE.parent / "native_rd_crop_classification" / "prepare.py"
    spec = spec_from_file_location("native_crop_admission", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.DAYS != DAYS:
        raise ValueError("historical ordinary source scope changed")
    return module


def safe_group(safe):
    fields = safe.removesuffix(".SAFE").split("_")
    if len(fields) != 10 or not re.fullmatch(r"S1[AB]", fields[0]):
        raise ValueError("unsupported Sentinel-1 SAFE name")
    date = fields[5][:8]
    if date not in DAYS or not fields[7].isdigit() or not re.fullmatch(r"[A-Fa-f0-9]{6}", fields[8]):
        raise ValueError("SAFE outside the ordinary development allowlist")
    return fields[0], fields[7], fields[8].upper(), date


def focused_path(root, day, key):
    if day in DAYS[:5]:
        return root / "slc_local/train" / f"DB_OPENSAR_VD_{key}_SLC_VH.tiff"
    if day in DAYS[5:7]:
        return root / "focused_ceiling/private" / day / "slc" / f"{key}.npy"
    return root / "later_paired_focus/private" / day / f"{key}.npy"


def supported_window(geom, center_row, center_col, pulse_count):
    tp = int(np.floor(geom.pulse(center_row) + 0.5))
    cp = int(np.floor(center_col + 0.5))
    pi = np.arange(tp - pulse_count // 2, tp + pulse_count // 2)
    ci = np.arange(cp - HALF_RANGE, cp + HALF_RANGE + 1)
    if not np.all(geom.valid(pi[:, None], ci[None, :])):
        return None
    rows, _ = geom.focused(pi, 0)
    focused_rows = slice(int(np.ceil(rows[0])), int(np.floor(rows[-1])) + 1)
    native_window = (slice(int(pi[0]), int(pi[-1]) + 1), slice(int(ci[0]), int(ci[-1]) + 1))
    return native_window, (focused_rows, native_window[1])


def supported_signal(values):
    return values.size > 0 and np.isfinite(values).all() and bool(np.any(values))


def pair_power(anchor, focused_readings):
    geo, row, col, raw_path, focus_path = anchor
    supported = {n: supported_window(geo, row, col, n) for n in LENGTHS}
    if not any(supported.values()):
        return supported, {}, {}
    if raw_path is None:
        native = None
    else:
        native = np.load(raw_path, mmap_mode="r", allow_pickle=False)
        if native.shape != (geo.rc_height, 512) or native.dtype != np.complex64:
            raise ValueError("retained native measurement differs from its source shape or type")
    comparison = None
    if focus_path.is_file():
        comparison = tifffile.imread(focus_path) if focus_path.suffix == ".tiff" else np.load(
            focus_path, mmap_mode="r", allow_pickle=False)
        if comparison.shape != (512, 512):
            raise ValueError("retained focused chip is not in the expected 512-by-512 grid")
        focused_readings[str(comparison.dtype)] += 1
    window_ok, pair_error = {}, {}
    for n, bounds in supported.items():
        if bounds is None or native is None:
            continue
        signal = native[bounds[0]]
        if signal.shape != (n, 2 * HALF_RANGE + 1) or not supported_signal(signal):
            continue
        window_ok[n] = True
        if comparison is not None and supported_signal(comparison[bounds[1]]):
            weighted = signal.astype(np.complex128) * np.hanning(n)[:, None]
            energy = np.linalg.norm(weighted)**2
            if energy > 0:
                spectrum = fft(weighted, axis=0, norm="ortho")
                error = abs(np.linalg.norm(spectrum)**2 / energy - 1.0)
                if error > 1e-12:
                    raise ValueError("unitary FFT energy check failed")
                pair_error[n] = float(error)
    return supported, window_ok, pair_error


def aggregate(rows, outside):
    stages = ("candidate", "physical", "material_native", "physically_paired", "physically_paired_outside_fit_chips")
    counts = {str(n): Counter({f"{stage}_{role}": 0 for stage in stages for role in ROLES.values()})
              for n in LENGTHS}
    within_parent_swath = {str(n): defaultdict(Counter) for n in LENGTHS}
    errors = []
    for event in rows:
        role = event["role"]
        for n in LENGTHS:
            stage = counts[str(n)]
            stage[f"candidate_{role}"] += 1
            if any(row["support"][n] is not None for row in event["chips"]):
                stage[f"physical_{role}"] += 1
            if any(n in row["window_ok"] for row in event["chips"]):
                stage[f"material_native_{role}"] += 1
            eligible = [row for row in event["chips"] if n in row["pair_error"]]
            if eligible:
                stage[f"physically_paired_{role}"] += 1
                stage[f"physically_paired_outside_fit_chips_{role}"] += int(outside(event))
                errors.extend(row["pair_error"][n] for row in eligible)
                primary_swath = min(row["swath"] for row in eligible)
                within_parent_swath[str(n)][event["parent"], primary_swath][role] += 1
    for n, groups in within_parent_swath.items():
        counts[n]["balanced_pairs_within_parent_swath"] = sum(min(row.values()) for row in groups.values() if len(row) == 2)
        counts[n]["parent_swath_groups_with_both_roles"] = sum(len(row) == 2 for row in groups.values())
    return {"counts_by_length": counts, "max_parseval_relative_error": max(errors, default=None)}


def measure(root, data):
    source = use_existing_source()
    upstream, admitted = source.census(root)
    from rc_geolocation import ChipGeometry
    raw_files = source.native_locations(root, data)
    xml_dir = root / "intake_local/full_labels/train"
    shape_file = root / "chart_detection/charts_private/train/index_private.json"
    shapes = {str(z["patch"]): tuple(z["native_shape"]) for z in source.read(shape_file)}
    safe = source.read(xml_dir / "patch_to_acquisition.json")["id_to_sar_product"]
    partitions = {name: {safe_group(product)[:3] for product in set(safe.values())
                         if safe_group(product)[3] in selection} for name, selection in GROUPS.items()}
    if sum(map(len, partitions.values())) != len(set().union(*partitions.values())):
        raise ValueError("at least one actual SAFE acquisition occurs in two group roles")
    paired_focused_dtypes = Counter()
    events = {}
    fit_polygons = []
    for key, row in admitted.items():
        product = safe[key]
        parent = safe_group(product)
        day = parent[3]
        if day != row["day"]:
            raise ValueError("SAFE and registered reference dates differ")
        xml = ET.parse(xml_dir / f"DB_OPENSAR_VD_{key}.xml").getroot()
        obj, = xml.findall(".//List_of_ships/Ship")
        center = obj.find("Centroid_Position")
        px = float(center.findtext("Scene_Line")) - 1, float(center.findtext("Scene_Sample")) - 1
        geo = ChipGeometry.from_metadata(xml, root / "engineering_local/safe_annotations", shapes[key])
        obs = (geo, *px, raw_files.get(key), focused_path(root, day, key))
        support, window_ok, pair_error = pair_power(obs, paired_focused_dtypes)
        if day in GROUPS["fit"] and pair_error:
            fit_polygons.append(Polygon(zip(geo.longitudes, geo.latitudes)))
        event_key = parent[:3], row["event"]
        event = events.setdefault(event_key, {"day": day, "parent": parent[:3], "role": ROLES[row["label"]], "chips": [],
                                              "point": Point(row["lon"], row["lat"])})
        if event["role"] != ROLES[row["label"]]:
            raise ValueError("one upstream event has competing verified roles")
        event["chips"].append({"support": support, "window_ok": window_ok, "pair_error": pair_error, "swath": row["swath"]})
    tree = STRtree(fit_polygons)
    outside_fit = lambda e: e["day"] not in GROUPS["fit"] and not len(tree.query(e["point"], predicate="within"))
    result = {"ordinary_openSAR_train_only": True, "formal_data_accessed": False,
              "downloaded_new_files": False, "training_or_scores_generated": False,
              "number_of_unique_parents_by_partition": {k: len(v) for k, v in partitions.items()},
              "partition_dates": GROUPS, "partition_parent_overlap": 0,
              "same_observation_pair": "measured VH native RC samples and focused VH magnitude patch on same parent and crop ID",
              "window_range_bins": 2 * HALF_RANGE + 1, "focused_dtype_materialized": paired_focused_dtypes,
              "stage_upstream_by_date": upstream,
              "by_date": {day: aggregate((e for e in events.values() if e["day"] == day), outside_fit) for day in DAYS},
              "by_partition": {name: aggregate((e for e in events.values() if e["day"] in selection), outside_fit)
                               for name, selection in GROUPS.items()}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=pathlib.Path)
    parser.add_argument("data", type=pathlib.Path)
    options = parser.parse_args()
    receipt = measure(options.project, options.data)
    (HERE / "admission.json").write_text(json.dumps(receipt, indent=2, default=dict) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
