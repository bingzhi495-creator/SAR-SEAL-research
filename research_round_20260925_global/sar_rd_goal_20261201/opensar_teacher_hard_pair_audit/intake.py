"""Enumerate same-acquisition complex RC and focused VH chip pairs from ordinary OpenSAR inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from typing import NamedTuple

import numpy as np
import tifffile


PUBLIC = Path(__file__).resolve().parents[1]
GEOGRAPHY = PUBLIC / "opensar_region_heldout_nonship_intake" / "study.py"
ADMISSION = PUBLIC / "native_rd_parent_split_admission" / "admit.py"
CROP_SOURCE = PUBLIC / "native_rd_crop_classification" / "prepare.py"
NATIVE = re.compile(
    r"(s1[ab])-iw-raw-s-vh-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([a-f0-9]{6})-IW([123])-VD_(\d+)_rescaled\.npy",
    re.IGNORECASE,
)
FOCUSED = re.compile(r"DB_OPENSAR_VD_(\d+)_SLC_VH\.tiff")
HALF_TIME, HALF_RANGE = 64, 16
WIDTH = 2 * HALF_RANGE + 1
DISTANCE_M = 25_000


class Pair(NamedTuple):
    chip: str
    product: str
    swath: str
    role: int
    source_id: str
    focused_path: Path
    native_path: Path
    focused_center: tuple[float, float]
    native_center: tuple[int, int]
    native_bounds: tuple[slice, slice]
    focused_bounds: tuple[slice, slice]
    focused_first_row: float
    focused_row_step: float
    train_distance_m: float | None


class Cohort(NamedTuple):
    train: tuple[Pair, ...]
    val: tuple[Pair, ...]
    val_strict: tuple[Pair, ...]
    summary: dict


def read_slc(path):
    """Retain complex TIFF, I/Q TIFF or verified old nonnegative-amplitude NPY semantics."""
    array = tifffile.imread(path) if path.suffix.lower() in {".tif", ".tiff"} else np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape in {(512, 512, 2), (2, 512, 512)} and path.suffix.lower() in {".tif", ".tiff"}:
        i, q = np.moveaxis(array, -1, 0) if array.shape[-1] == 2 else array
        if not np.issubdtype(i.dtype, np.number) or np.iscomplexobj(i):
            raise ValueError("Unexpected SLC I/Q encoding")
        array = i.astype(np.float64) + 1j * q.astype(np.float64)
    if array.shape != (512, 512) or not np.issubdtype(array.dtype, np.number):
        raise ValueError("Unexpected SLC dimensions or encoding")
    if not np.iscomplexobj(array) and np.any(array < 0):
        raise ValueError("A real SLC cache must represent amplitude, not signed I/Q or dB")
    return array


def checked_native(chip, product, swath, path):
    parts = product.removesuffix(".SAFE").split("_")
    match = NATIVE.fullmatch(path.name)
    if (match is None or match[7] != chip or match[6] != swath
            or (match[1].upper(), match[4], match[5].upper()) != (parts[0], parts[7], parts[8])
            or max(match[2].upper(), parts[5]) >= min(match[3].upper(), parts[6])):
        raise ValueError("RC array name does not match the chip, product and subswath")
    native = np.load(path, mmap_mode="r", allow_pickle=False)
    if native.ndim != 2 or native.shape[1] != 512 or native.dtype != np.dtype("<c8"):
        raise ValueError("Expected original 512-column complex64 RC data")
    return native


def support_ok(values):
    if not values.size or not np.isfinite(values).all():
        return False
    active = values != 0
    return bool(active.any(axis=0).all() and active.any(axis=1).all())


def checked_pair(chip, product, swath, role, source_id, obj, geometry, native, focus, paths, distance):
    point = obj.find("Centroid_Position")
    row = float(point.findtext("Scene_Line")) - 1
    col = float(point.findtext("Scene_Sample")) - 1
    pulse, column = np.floor(np.array([geometry.pulse(row), col]) + 0.5).astype(int)
    pulses = np.arange(pulse - HALF_TIME, pulse + HALF_TIME)
    columns = np.arange(column - HALF_RANGE, column + HALF_RANGE + 1)
    if not geometry.valid(pulses[:, None], columns[None, :]).all():
        return None
    focused_rows, _ = geometry.focused(pulses, column)
    lo = int(np.floor(focused_rows[0]))
    hi = int(np.ceil(focused_rows[-1]))
    if hi <= lo or lo < 0 or hi >= 512:
        return None
    # The interpolation's integer endpoints must also be inside the SLC-valid mask.
    integer_pulses = geometry.pulse(np.arange(lo, hi + 1))
    if not geometry.valid(integer_pulses[:, None], columns[None, :]).all():
        return None
    range_slice = slice(int(columns[0]), int(columns[-1]) + 1)
    native_bounds = (slice(int(pulses[0]), int(pulses[-1]) + 1), range_slice)
    focused_bounds = (slice(lo, hi + 1), range_slice)
    if not support_ok(native[native_bounds]) or not support_ok(focus[focused_bounds]):
        return None
    identity = sha256(f"{product}\0{source_id}".encode()).hexdigest()
    return Pair(chip, product, swath, role, identity, *paths, (row, col), (int(pulse), int(column)),
                native_bounds, focused_bounds, float(focused_rows[0]), 1.0 / geometry.slope, distance)


def load_views(row: Pair):
    """Return native complex samples and SLC linear power on the declared common support."""
    native = checked_native(row.chip, row.product, row.swath, row.native_path)[row.native_bounds].copy()
    slc = read_slc(row.focused_path)[row.focused_bounds]
    if native.shape != (2 * HALF_TIME, WIDTH) or not support_ok(native) or not support_ok(slc):
        raise ValueError("The validated common support changed")
    power = np.square(np.abs(slc.astype(np.complex128)))
    indices = row.focused_first_row + row.focused_row_step * np.arange(2 * HALF_TIME) - row.focused_bounds[0].start
    indices = np.clip(indices, 0, len(power) - 1)
    earlier = np.floor(indices).astype(np.intp)
    later = np.minimum(earlier + 1, len(power) - 1)
    weight = (indices - earlier)[:, None]
    return native, power[earlier] * (1 - weight) + power[later] * weight


def separate_strict(xml, obj):
    if not all(xml.findtext(f"SARData/{tag}", "").isdigit() for tag in ("L0_burst_id", "L1_burst_id")):
        return False
    rc = obj.find("BoundingBox_RC_Local")
    slc = obj.find("BoundingBox")
    if rc is None or slc is None:
        return False
    a, b, left, right = [int(rc.findtext(k)) for k in ("Top", "Bottom", "Left", "Right")]
    return (a <= b and 0 <= left <= right < 512
            and (left, right) == (int(slc.findtext("Left")) - 1, int(slc.findtext("Right")) - 1))


def keep_entry(entries, row):
    previous = entries.get(row.source_id)
    if previous and previous.role != row.role:
        raise ValueError("One source ID has conflicting classes")
    if previous is None or priority(row) > priority(previous):
        entries[row.source_id] = row


def priority(row):
    y, x = row.focused_center
    return min(y, 511 - y, x, 511 - x), -int(row.chip)


def unique(rows):
    return tuple(sorted(rows.values(), key=lambda r: (r.product, int(r.chip), r.source_id)))


def scope(rows):
    grouped = defaultdict(Counter)
    for row in rows:
        grouped[row.product[-4:]]["ship" if row.role else "explicit_nonship"] += 1
    return {"ships": sum(r.role for r in rows), "explicit_nonships": sum(r.role == 0 for r in rows),
            "parents": len(grouped), "by_parent": {key: dict(value) for key, value in sorted(grouped.items())}}


def enumerate_cohort(project: Path, data: Path) -> Cohort:
    """Use only official train/VAL labels and existing ordinary array copies. No array is written."""
    prior = runpy.run_path(str(GEOGRAPHY))
    # Separate runpy copies keep the prior documented admission and array routing unchanged.
    crop_source = runpy.run_path(str(CROP_SOURCE))
    focused_path = runpy.run_path(str(ADMISSION))["focused_path"]
    _, admitted = crop_source["census"](project)
    from rc_geolocation import ChipGeometry

    author = prior["AUDIT"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        train_xml, val_xml = pool.map(prior["cache_labels"], ("train", "val"))
    train_products = {xml.findtext("SARData/SARProduct") for xml in train_xml.values()}
    val_products = {xml.findtext("SARData/SARProduct") for xml in val_xml.values()}
    if len(train_products) != 10 or len(val_products) != 2 or any(
            author["fold_overlap"](author["identifier"](a), author["identifier"](b))
            for a in train_products for b in val_products):
        raise ValueError("Unexpected author acquisition partition")
    source = prior["test_identities"](project / "engineering_local/SLCvalidation.csv", train_products | val_products)
    train_rd = crop_source["native_locations"](project, data)
    val_rd = {NATIVE.fullmatch(path.name)[7]: path for path in (project / "weak_ranking/val_private").glob("*-vh-*-VD_*_rescaled.npy")}
    val_focused = {FOCUSED.fullmatch(path.name)[1]: path for path in (project / "slc_local/val").glob("*_SLC_VH.tiff")}
    if val_rd.keys() != val_xml.keys() or val_focused.keys() != val_xml.keys():
        raise ValueError("Expected complete ordinary author validation copies in both views")
    training_shapes = [author["sample_geometry"](xml) for xml in train_xml.values()]
    by_product = defaultdict(list)
    for chip, xml in val_xml.items():
        by_product[xml.findtext("SARData/SARProduct")].append((chip, xml, author["sample_geometry"](xml)))
    val_distances = {}
    for entries in by_product.values():
        distances, _ = prior["coverage"](training_shapes, entries)
        val_distances.update({row[0]: float(d) for row, d in zip(entries, distances, strict=True)})
    counts = Counter()
    train, val, strict = {}, {}, {}
    for phase, labels, paths in (("train", train_xml, train_rd), ("val", val_xml, val_rd)):
        for chip in sorted(labels if phase == "val" else admitted, key=int):
            xml = labels[chip]
            product = xml.findtext("SARData/SARProduct")
            swath = xml.findtext("SARData/SLCSwath")
            distance = val_distances.get(chip) if phase == "val" else None
            if phase == "val":
                focus_path = val_focused[chip]
            else:
                official = project / "slc_local/train" / f"DB_OPENSAR_VD_{chip}_SLC_VH.tiff"
                focus_path = official if official.is_file() else focused_path(project, admitted[chip]["day"], chip)
            raw_path = paths.get(chip)
            if raw_path is None or not focus_path.is_file():
                counts[f"{phase}_missing_view_crops"] += 1
                continue
            reference_objects = []
            for obj in xml.findall(".//List_of_ships/Ship"):
                role = obj.findtext("Is_Vessel", "").upper()
                confidence = obj.findtext("Confidence", "").upper()
                if role not in {"TRUE", "FALSE"} or confidence not in {"HIGH", "MEDIUM"}:
                    continue
                center = obj.find("Centroid_Position")
                key = prior["label_key"](swath, center.findtext("Latitude"), center.findtext("Longitude"))
                hit = source[product].get(key)
                if hit is None or not hit[0] or hit[1:] != (role, confidence):
                    counts[f"{phase}_unconfirmed_label_records"] += 1
                    continue
                label = int(role == "TRUE")
                if phase == "train" and (admitted[chip]["event"], admitted[chip]["label"]) != (hit[0], label):
                    raise ValueError("Archived training label disagrees with documented admission")
                reference_objects.append((label, hit[0], obj))
            if not reference_objects:
                continue
            raw = checked_native(chip, product, swath, raw_path)
            focused = read_slc(focus_path)
            counts[f"{phase}_opened_{focus_path.suffix.lower()}_{focused.dtype.name}"] += 1
            geometry = ChipGeometry.from_metadata(xml, project / "engineering_local/safe_annotations", raw.shape)
            for role, identity, obj in reference_objects:
                pair = checked_pair(chip, product, swath, role, identity, obj, geometry, raw, focused,
                                    (focus_path, raw_path), distance)
                if pair is None:
                    counts[f"{phase}_objects_without_common_window"] += 1
                    continue
                keep_entry(train if phase == "train" else val, pair)
                if phase == "val" and distance > DISTANCE_M and separate_strict(xml, obj):
                    keep_entry(strict, pair)
    train_rows, val_rows, strict_rows = map(unique, (train, val, strict))
    return Cohort(train_rows, val_rows, strict_rows, {
        "train": scope(train_rows), "val": scope(val_rows), "val_strict": scope(strict_rows),
        "train_distance_threshold_m": DISTANCE_M, "cached_input_checks": dict(sorted(counts.items())),
        "formal_scored_water_km2": 0,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(enumerate_cohort(args.project, args.data).summary, sort_keys=True, indent=2))
