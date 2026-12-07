"""Admit identity-verified OpenSAR training IW3 nonships with common real VH support."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
import sys
import tarfile
from xml.etree import ElementTree

import numpy as np
import zstandard


PUBLIC = Path(__file__).resolve().parents[1]
LABELS_SHA = "eacce986c1c63e5ee508bae84c7d8c743f49a8bab32f8ef9046c802d685ec91b"
CSV_SHA = "ad4b99a7a08a6d09e9dff3a7b0be26e2f315975ccaadfcc11607ea502ab0cf08"
WINDOW_PULSES, WINDOW_COLUMNS = 128, 33
MEMBER = re.compile(r"labels/DB_OPENSAR_VD_([0-9]+)[.]xml")
NATIVE = re.compile(
    r"(s1[ab])-iw-raw-s-vh-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([a-f0-9]{6})-IW([123])-VD_(\d+)_rescaled\.npy",
    re.IGNORECASE,
)
HIGH_MEDIUM = {"HIGH", "MEDIUM"}


@dataclass(frozen=True)
class Record:
    product: str
    swath: str
    role: int
    identity: str
    chip: str
    burst: int
    rate_bins: float
    signal: np.ndarray
    both_centers_observed: bool

    def features(self, feature_callback, shift=0):
        if shift not in (0, 1):
            raise ValueError("Use the nominal center or the center one pulse later")
        if shift == 1 and not self.both_centers_observed:
            return None
        return self.product, self.swath, self.role, feature_callback(self.signal[shift:shift + WINDOW_PULSES], self.rate_bins)


@dataclass(frozen=True)
class Cohort:
    original: tuple[Record, ...]
    added: tuple[Record, ...]
    report: dict


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected publisher file revision: {path.name}")
    return raw


def label_map(project):
    raw = verified_bytes(project / "engineering_local/train_labels.tar.zst", LABELS_SHA)
    labels = {}
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(raw)) as payload:
        with tarfile.open(fileobj=payload, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                match = MEMBER.fullmatch(member.name)
                if not match or match[1] in labels or member.size > 70_000:
                    raise ValueError("Unexpected public label archive member")
                labels[match[1]] = ElementTree.parse(archive.extractfile(member)).getroot()
    if len(labels) != 2671 or len({product(x) for x in labels.values()}) != 10:
        raise ValueError("Expected the complete author training labels and ten mother acquisitions")
    return labels


def product(label):
    return label.findtext("SARData/SARProduct")


def label_key(mother, swath, lat, lon):
    return mother, swath, f"{float(lat):.7f}", f"{float(lon):.7f}"


def reference_catalog(project, products):
    raw = verified_bytes(project / "engineering_local/SLCvalidation.csv", CSV_SHA)
    catalog = {}
    for row in csv.DictReader(raw.decode("utf-8-sig").splitlines()):
        mother = row["SLC_product_identifier"]
        if mother not in products:
            continue
        key = label_key(mother, row["swath_index"], row["detect_lat"], row["detect_lon"])
        value = row["detect_id"], row["is_vessel"].upper(), row["confidence"].upper()
        if catalog.setdefault(key, value) != value:
            raise ValueError("Conflicting identities in the official reference CSV")
    return catalog


def identify(catalog, mother, swath, obj):
    center = obj.find("Centroid_Position")
    event = catalog.get(label_key(mother, swath, center.findtext("Latitude"), center.findtext("Longitude")))
    if event is None or not event[0] or event[1:] != (obj.findtext("Is_Vessel", "").upper(), obj.findtext("Confidence", "").upper()):
        raise ValueError("The XML object does not exactly match its source identity, role and confidence")
    return event


def native_input(path, chip, label, geometry_factory, safe_root):
    match = NATIVE.fullmatch(path.name)
    mission, _, _, _, _, t0, t1, orbit, take, _ = product(label).lower().split("_")
    swath = label.findtext("SARData/SLCSwath")
    if (match is None or match[7] != chip or (match[1].lower(), match[4], match[5].lower(), match[6]) != (mission, orbit, take, swath)
            or max(match[2].lower(), t0) >= min(match[3].lower(), t1)):
        raise ValueError("Native array filename differs from the exact chip, product or swath")
    native = np.load(path, mmap_mode="r", allow_pickle=False)
    if native.ndim != 2 or native.shape[1] != 512 or native.dtype != np.dtype("<c8"):
        raise ValueError("Expected the author VH range-compressed complex64 array")
    return native, geometry_factory(label, safe_root, native.shape)


def center_of(obj):
    point = obj.find("Centroid_Position")
    return float(point.findtext("Scene_Line")) - 1, float(point.findtext("Scene_Sample")) - 1


def supported(signal):
    if not np.isfinite(signal).all():
        return False
    active = signal != 0
    return bool(active.any(axis=0).all() and active.any(axis=1).all())


def extract(native, geometry, row, col):
    pulse, column = np.floor(np.array([geometry.pulse(row), col]) + 0.5).astype(int)
    half_pulse, half_range = WINDOW_PULSES // 2, WINDOW_COLUMNS // 2
    pulses = np.arange(pulse - half_pulse, pulse + half_pulse)
    columns = np.arange(column - half_range, column + half_range + 1)
    if not geometry.valid(pulses[:, None], columns[None, :]).all():
        return None, False, None
    dual = bool(geometry.valid(pulses[-1] + 1, columns).all())
    coordinates = (slice(int(pulses[0]), int(pulses[-1]) + 1 + dual), slice(int(columns[0]), int(columns[-1]) + 1))
    return native[coordinates].copy(), dual, (pulses[0], pulses[-1] + dual, columns[0], columns[-1])


def overlaps_other_role(obj, neighbors, geometry, bounds):
    first, last, left, right = bounds
    rows, _ = geometry.focused(np.array([first, last]), left)
    for other, identity in neighbors:
        if other is obj or (identity is not None and identity[1] == "FALSE" and identity[2] in HIGH_MEDIUM):
            continue
        box = other.find("BoundingBox")
        if box is None:
            row, col = center_of(other)
            top = bottom = row
            lo = hi = col
        else:
            top, bottom, lo, hi = (float(box.findtext(k)) - 1 for k in ("Top", "Bottom", "Left", "Right"))
        if top <= rows[1] and rows[0] <= bottom and lo <= right and left <= hi:
            return True
    return False


def insert(records, record, priority):
    key = record.product, record.identity
    earlier = records.get(key)
    if earlier is not None and earlier[1].role != record.role:
        raise ValueError("A single source identity has conflicting roles")
    if earlier is None or priority > earlier[0]:
        records[key] = priority, record


def create_record(chip, label, identity, role, signal, dual, geometry, center, rate_function):
    rate, prf = rate_function(geometry, label, center[1])
    dwell = 40 / prf
    return Record(product(label), label.findtext("SARData/SLCSwath"), role, identity, chip,
                  int(label.findtext("SARData/L0_burst_id", "-1")), rate * dwell * dwell, signal, dual)


def cohort(project, data):
    """Return in-memory windows only, without reading author VAL or test waveforms."""
    crop = runpy.run_path(str(PUBLIC / "native_rd_crop_classification/prepare.py"))
    reference = runpy.run_path(str(PUBLIC / "rd_disjoint_spectral_rank/study.py"))
    _, admitted = crop["census"](project)
    sys.path.insert(0, str(project))
    from rc_geolocation import ChipGeometry

    labels = label_map(project)
    catalog = reference_catalog(project, {product(label) for label in labels.values()})
    locations = crop["native_locations"](project, data)
    safe_root = project / "engineering_local/safe_annotations"
    original, candidates, potential = {}, {}, {}
    ledger = defaultdict(Counter)
    for chip, label in sorted(labels.items(), key=lambda item: int(item[0])):
        mother, swath = product(label), label.findtext("SARData/SLCSwath")
        if chip not in admitted and swath != "3":
            continue
        stat = ledger[mother]
        objects = label.findall(".//List_of_ships/Ship")
        negatives = [obj for obj in objects if obj.findtext("Is_Vessel", "").upper() == "FALSE"
                     and obj.findtext("Confidence", "").upper() in HIGH_MEDIUM]
        if swath == "3" and negatives:
            stat["IW3_label_crops"] += 1
            stat["IW3_label_records"] += len(negatives)
            if chip not in locations:
                stat["IW3_unavailable_crops"] += 1
            else:
                stat["IW3_available_crops"] += 1
            for obj in negatives:
                identity = identify(catalog, mother, swath, obj)[0]
                potential.setdefault((mother, identity), set()).add(chip in locations)
        if chip not in locations or (chip not in admitted and not negatives):
            continue
        raw, geometry = native_input(locations[chip], chip, label, ChipGeometry.from_metadata, safe_root)
        neighbors = [(obj, identify(catalog, mother, swath, obj) if chip in admitted or obj in negatives else None)
                     for obj in objects]
        for obj, identity in neighbors:
            if chip not in admitted and obj not in negatives:
                continue
            center = center_of(obj)
            waveform, dual, bounds = extract(raw, geometry, *center)
            if waveform is None:
                if obj in negatives and swath == "3":
                    stat["IW3_incomplete_physical_nominal_records"] += 1
                continue
            role = int(identity[1] == "TRUE")
            both = dual and supported(waveform[:WINDOW_PULSES]) and supported(waveform[1:])
            margin = min(*center, *(511 - v for v in center))
            priority = margin, -int(chip)
            if chip in admitted:
                previous = admitted[chip]
                if (identity[0], swath, role, margin) != (previous["event"], previous["swath"], previous["label"], previous["margin"]):
                    raise ValueError("Legacy census no longer agrees with source identities")
                record = create_record(chip, label, identity[0], role, waveform, both, geometry, center, reference["azimuth_rate"])
                insert(original, record, priority)
            if obj not in negatives or swath != "3":
                continue
            if not both:
                stat["IW3_incomplete_dual_center_records"] += 1
                continue
            if overlaps_other_role(obj, neighbors, geometry, bounds):
                stat["IW3_ship_or_uncertain_box_overlap_records"] += 1
                continue
            stat["IW3_verified_common_records"] += 1
            record = create_record(chip, label, identity[0], role, waveform, both, geometry, center, reference["azimuth_rate"])
            insert(candidates, record, priority)

    old = tuple(record for _, record in original.values())
    if Counter(record.role for record in old) != {0: 86, 1: 265}:
        raise ValueError("The original author training cohort did not reproduce")
    added = tuple(record for key, (_, record) in candidates.items() if key not in original)
    for key, sites in potential.items():
        ledger[key[0]]["IW3_label_unique"] += 1
        ledger[key[0]]["IW3_available_unique"] += True in sites
    for record in old:
        label = "ship" if record.role else "nonship"
        ledger[record.product][f"legacy_IW{record.swath}_{label}"] += 1
        ledger[record.product][f"legacy_IW{record.swath}_{label}_both_centers"] += record.both_centers_observed
    for key, (_, record) in candidates.items():
        stat = ledger[record.product]
        stat["IW3_verified_common_unique"] += 1
        if key in original:
            stat["IW3_candidate_identity_already_in_original"] += 1
            stat["IW3_candidate_identity_original_other_swath"] += original[key][1].swath != "3"
    bursts = defaultdict(set)
    for record in added:
        ledger[record.product]["IW3_new_unique"] += 1
        bursts[record.product].add(record.burst)
    for mother, group in bursts.items():
        ledger[mother]["IW3_new_distinct_bursts"] = len(group)
    report = {"labels_sha256": LABELS_SHA, "source_CSV_sha256": CSV_SHA, "published_training_xml": len(labels),
              "official_train_parents": len(ledger), "network_bytes": 0, "formal_scored_water_km2": 0,
              "original_rows": len(old), "added_rows": len(added),
              "by_mother": {mother: dict(sorted(stat.items())) for mother, stat in sorted(ledger.items())}}
    return Cohort(old, added, report)


def rows(project, data, feature_callback, shift=0):
    selected = cohort(project, data)
    assembled = (record.features(feature_callback, shift) for record in selected.original + selected.added)
    return [row for row in assembled if row is not None]


def additional_rows(project, data, feature_callback, shift=0):
    return [record.features(feature_callback, shift) for record in cohort(project, data).added]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--receipt", type=Path)
    options = parser.parse_args()
    result = json.dumps(cohort(options.project, options.data).report, indent=2, sort_keys=True) + "\n"
    if options.receipt is None:
        print(result, end="")
    else:
        options.receipt.write_text(result, encoding="utf-8", newline="\n")
