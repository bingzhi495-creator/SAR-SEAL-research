"""Build the ordinary same-crop RC/RD/focused teacher inputs without persisting identities."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.fft import fft, fftshift
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree
import tifffile


HERE = Path(__file__).resolve().parent
ADMISSION = HERE.parent / "native_rd_parent_split_admission"
sys.path.insert(0, str(ADMISSION))
from admit import DAYS, GROUPS, focused_path, pair_power, safe_group, supported_signal, use_existing_source


PULSES, COLUMNS = 128, 33
VIEW_NAMES = ("rc", "rd", "focused")
SPLIT_NAMES = dict(fit="fit", calibration="cal", acquisition_held_out="held")
HANN = np.hanning(PULSES)[:, None]
META_DTYPES = {"y": np.int32, "day": "U8", "iw": np.int32, "split": "U4",
               "outside_fit": np.bool_, "focus_complex": np.bool_}


def relative_db(power):
    if power.shape != (PULSES, COLUMNS) or not np.isfinite(power).all() or power.min() < 0:
        raise ValueError("invalid power view")
    reference = power.mean(dtype=np.float64)
    if reference <= 0:
        raise ValueError("zero-energy input view")
    db = 10.0 * np.log10(np.maximum(power / reference, 1e-12))
    return (np.clip(db, -24.0, 24.0) / 24.0).astype(np.float32)


def common_geometry_focused_power(focused, native_rows, focused_bounds, geometry):
    source = focused[focused_bounds]
    if not supported_signal(source) or (not np.iscomplexobj(source) and np.any(source < 0)):
        raise ValueError("focused crop has invalid field/amplitude")
    power = np.square(np.abs(source).astype(np.float64))
    azimuth_pulses = np.arange(native_rows.start, native_rows.stop)
    mapped, _ = geometry.focused(azimuth_pulses, 0)
    # The original admission checked the integer rows in focused_bounds. Keep
    # the fractional edge samples inside that same support.
    local = np.clip(mapped - focused_bounds[0].start, 0, len(power) - 1)
    lower = np.floor(local).astype(np.intp)
    upper = np.minimum(lower + 1, len(power) - 1)
    fraction = (local - lower)[:, None]
    return (1.0 - fraction) * power[lower] + fraction * power[upper]


def make_views(anchor, bounds):
    geom, _, _, raw_path, focus_path = anchor
    native = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    source_window = native[bounds[0]]
    if source_window.shape != (PULSES, COLUMNS) or source_window.dtype != np.complex64:
        raise ValueError("selected native input shape or complex dtype changed")
    tapered = source_window.astype(np.complex128) * HANN
    rc_power = np.square(np.abs(tapered))
    rd_power = np.square(np.abs(fftshift(fft(tapered, axis=0, norm="ortho"), axes=0)))
    parseval = abs(rd_power.sum() / rc_power.sum() - 1.0)
    if not np.isfinite(parseval) or parseval > 1e-12:
        raise ValueError("RC-to-RD energy check failed")
    slc = tifffile.imread(focus_path) if focus_path.suffix == ".tiff" else np.load(
        focus_path, mmap_mode="r", allow_pickle=False)
    slc_power = common_geometry_focused_power(slc, bounds[0][0], bounds[1], geom)
    views = tuple(relative_db(power) for power in (rc_power, rd_power, slc_power))
    return views, bool(np.iscomplexobj(slc)), float(parseval)


def ordinary_selected(root, data):
    source = use_existing_source()
    _, admitted = source.census(root)
    from rc_geolocation import ChipGeometry
    files = source.native_locations(root, data)
    xml_dir = root / "intake_local/full_labels/train"
    shape_file = root / "chart_detection/charts_private/train/index_private.json"
    shapes = {str(item["patch"]): tuple(item["native_shape"]) for item in source.read(shape_file)}
    products = source.read(xml_dir / "patch_to_acquisition.json")["id_to_sar_product"]
    events, fit_polygons, focus_readings = {}, [], Counter()
    for key, row in admitted.items():
        parent = safe_group(products[key])
        day = parent[3]
        if day != row["day"] or day not in DAYS:
            raise ValueError("ordinary acquisition whitelist mismatch")
        xml = ET.parse(xml_dir / f"DB_OPENSAR_VD_{key}.xml").getroot()
        obj, = xml.findall(".//List_of_ships/Ship")
        center = obj.find("Centroid_Position")
        xy = [float(center.findtext(name)) - 1 for name in ("Scene_Line", "Scene_Sample")]
        geom = ChipGeometry.from_metadata(xml, root / "engineering_local/safe_annotations", shapes[key])
        anchor = geom, *xy, files.get(key), focused_path(root, day, key)
        support, _, pair_error = pair_power(anchor, focus_readings)
        if day in GROUPS["fit"] and pair_error:
            fit_polygons.append(Polygon(zip(geom.longitudes, geom.latitudes)))
        if PULSES not in pair_error:
            continue
        token = parent[:3], row["event"]
        order = int(row["swath"]), -row["margin"], int(key)
        candidate = dict(order=order, day=day, label=row["label"], anchor=anchor, bounds=support[PULSES],
                         lon=row["lon"], lat=row["lat"], iw=int(row["swath"]), parent=parent[:3])
        if token in events and events[token]["label"] != candidate["label"]:
            raise ValueError("same native source event has conflicting class")
        if token not in events or order < events[token]["order"]:
            events[token] = candidate
    rows = sorted(events.values(), key=lambda row: (row["day"], row["order"]))
    return rows, STRtree(fit_polygons)


def materialize(root, data):
    rows, fit_tree = ordinary_selected(root, data)
    by_day = {day: SPLIT_NAMES[part] for part, days in GROUPS.items() for day in days}
    fields = {name: [] for name in (*VIEW_NAMES, "y", "day", "iw", "split", "outside_fit", "focus_complex")}
    # Compare against the immediately preceding admission receipt. Event IDs used
    # to select a deterministic crop stay in ordinary process memory.
    comparison = json.loads((ADMISSION / "admission.json").read_bytes())
    counts = Counter()
    parents = {name: set() for name in SPLIT_NAMES.values()}
    errors = []
    for row in rows:
        day, label = row["day"], row["label"]
        split = by_day[day]
        outside = split != "fit" and not len(fit_tree.query(Point(row["lon"], row["lat"]), predicate="within"))
        arrays, focus_complex, error = make_views(row["anchor"], row["bounds"])
        for name, value in zip(VIEW_NAMES, arrays):
            fields[name].append(value)
        for name, value in dict(y=label, day=day, iw=row["iw"], split=split,
                                outside_fit=outside, focus_complex=focus_complex).items():
            fields[name].append(value)
        parents[split].add(row["parent"])
        errors.append(error)
        counts[day, label, "paired"] += 1
        counts[day, label, "outside"] += int(outside)
    for day, expected_day in comparison["by_date"].items():
        expected = expected_day["counts_by_length"][str(PULSES)]
        for label, role in ((1, "ship"), (0, "explicit_nonship")):
            if counts[day, label, "paired"] != expected[f"physically_paired_{role}"]:
                raise ValueError("paired class total differs from the admission receipt")
            if counts[day, label, "outside"] != expected[f"physically_paired_outside_fit_chips_{role}"]:
                raise ValueError("outside-fit scope differs from the admission receipt")
    if len(rows) != 306 or sum(map(len, parents.values())) != len(set().union(*parents.values())):
        raise ValueError("row count or acquisition partition isolation differs")
    arrays = {name: np.stack(fields[name]) for name in VIEW_NAMES}
    arrays.update({name: np.asarray(fields[name], dtype=dtype) for name, dtype in META_DTYPES.items()})
    if any(arrays[name].shape != (306, PULSES, COLUMNS) or arrays[name].dtype != np.float32 for name in VIEW_NAMES):
        raise ValueError("materialized view does not match the trainer contract")
    receipt = {"rows": len(rows), "view_shape": list(arrays["rd"].shape), "view_dtype": "float32",
               "training_started": False, "score_generated": False, "formal_data_read": False,
               "parent_counts": {name: len(items) for name, items in parents.items()}, "parent_overlap": 0,
               "max_rc_to_rd_parseval_relative_error": max(errors), "focused_interpolation": "linear in power by mapped focused row; endpoints clamped within admitted integer source rows",
               "rc_rd_window": "same symmetric 128-sample Hann; RD unitary azimuth FFT, fftshift rows",
               "normalization": "per-view mean linear power followed by relative dB, clipped ±24 then divided by 24",
               "scope": {}, "anonymous_dtypes": {name: str(arrays[name].dtype) for name in fields if name not in VIEW_NAMES}}
    for name in SPLIT_NAMES.values():
        take = arrays["split"] == name
        positive = arrays["y"] == 1
        receipt["scope"][name] = dict(rows=int(take.sum()), ship=int((take & positive).sum()),
                                      explicit_nonship=int((take & ~positive).sum()),
                                      complex_focused=int((take & arrays["focus_complex"]).sum()),
                                      outside_fit_ship=int((take & arrays["outside_fit"] & positive).sum()),
                                      outside_fit_nonship=int((take & arrays["outside_fit"] & ~positive).sum()))
    return arrays, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    expected = (args.data / "rd_parent_pair_work/cohort.npz").resolve()
    if output != expected:
        parser.error(f"expected the private working path {expected}")
    arrays, receipt = materialize(args.project, args.data)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name("cohort.building.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(output)
    finally:
        if tmp.exists():
            tmp.unlink()
    receipt["compressed_working_bytes"] = output.stat().st_size
    (HERE / "materialization.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
