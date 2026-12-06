"""Replay published frozen spectral classifiers on bounded public author-test IQ."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / "opensar_test_vh_prefix_rd"
ARCHIVE = PUBLIC / "opensar_test_archive_seek_admission"
MODELS = PUBLIC / "rd_disjoint_spectral_rank"
UPSTREAM = "https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv"
MODES = ("brightness", "zero", "average")
FRESH = "objects_only_in_arrays_23_to_45"


def read_json(path):
    return json.loads(path.read_bytes())


def eligible_window(wave, pulse, distance, begin, end):
    if wave.ndim != 2 or not (16 <= distance < wave.shape[1] - 16):
        return False
    if (pulse - 64 < 0 or pulse + 65 > wave.shape[0]
            or pulse - 63 < begin or pulse + 64 > end):
        return False
    region = wave[pulse - 64:pulse + 65, distance - 16:distance + 17]
    for pair in (region[:-1], region[1:]):
        active = pair != 0
        if not (active.any(axis=0).all() and active.any(axis=1).all()):
            return False
    return True


def threshold_counts(labels, scores, cut):
    decision = scores >= cut
    ship = labels == 1
    tp = int((decision & ship).sum())
    fp = int((decision & ~ship).sum())
    fn = int((~decision & ship).sum())
    return dict(tp=tp, fp=fp, fn=fn, ships=int(ship.sum()), explicit_nonships=int((~ship).sum()),
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None)


def frozen(project, data, reference, lock):
    training, _ = reference["training"](project, data)
    labels = Counter(row[2] for row in training)
    parents = {row[0] for row in training}
    if labels != {0: 86, 1: 265} or len(parents) != lock["train_parent_count"]:
        raise ValueError("Published training identities do not reproduce")
    fitted = {}
    for name in MODES:
        weights, predict = reference["fit"](training, name)
        digest = sha256(weights.astype("<f8").tobytes()).hexdigest()
        f = lock["model"][name]
        if digest != f["model_parameters_sha256"]:
            raise ValueError("Published classifier parameters changed: " + name)
        fitted[name] = (predict, f["threshold"], digest)
    return fitted, parents, labels


def public_inputs(library):
    initial = read_json(SOURCE / "receipt.json")
    large = read_json(ARCHIVE / "prefix_inspection.json")["prefix"]
    with ThreadPoolExecutor(2) as pool:
        labels_job = pool.submit(library["fetch"], "test_labels.tar.zst", library["LABEL_BYTES"])
        signal_job = pool.submit(library["fetch"], "test_range_compressed_rescaled.tar.zst",
                                 large["bytes"], library["TOTAL_SIGNAL_BYTES"])
        labels, label_receipt = labels_job.result()
        signal, signal_receipt = signal_job.result()
    if (label_receipt != initial["labels"] or signal_receipt["sha256"] != large["sha256"]
            or sha256(signal[:initial["source"]["bytes"]]).hexdigest() != initial["source"]["sha256"]):
        raise ValueError("Public author-test input fingerprint changed")
    return signal, library["read_labels"](labels), initial, signal_receipt


def published_roles(project, product):
    source = project / "engineering_local/SLCvalidation.csv"
    if source.is_symlink() or not source.is_file():
        raise ValueError("Expected ordinary ESA public label cache")
    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    expected = "ad4b99a7a08a6d09e9dff3a7b0be26e2f315975ccaadfcc11607ea502ab0cf08"
    if len(raw) != 5637279 or digest != expected:
        raise ValueError("Unexpected upstream public ESA CSV length or fingerprint: " + digest)
    rows = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    out = {}
    for row in rows:
        if row["SLC_product_identifier"] != product:
            continue
        coordinates = (row["swath_index"], f'{float(row["detect_lat"]):.7f}', f'{float(row["detect_lon"]):.7f}')
        item = row["detect_id"], row["is_vessel"].upper(), row["confidence"].upper()
        old = out.setdefault(coordinates, item)
        if old != item:
            raise ValueError("Different upstream identities at the same source coordinate")
    if not out:
        raise ValueError("No matching public source identities")
    return out, {"bytes": len(raw), "sha256": digest, "url": UPSTREAM}


def examples(raw, labels, initial, library, upstream):
    picked = ({}, {})
    partial = []
    audit = [Counter(), Counter()]
    members = 0
    for members, (name, payload) in enumerate(library["members"](raw, partial), 1):
        match = library["FILE"].fullmatch(Path(name).name)
        sensor, pol, start, stop, orbit, take, swath, chip = match.groups()
        label = labels[chip]
        source = label.findtext("SARData/SARProduct").split("_")
        if (label.findtext("SARData/SARProduct") != initial["mother_product"] or pol != "vh" or swath != "1"
                or source[0] != sensor.upper() or source[7:9] != [orbit, take.upper()]
                or max(source[5], start.upper()) >= min(source[6], stop.upper())):
            raise ValueError("Unexpected publishing provenance for TEST waveform")
        group_index = int(members > initial["entirely_read_vh_crops"])
        wave = np.load(BytesIO(payload), allow_pickle=False)
        if wave.ndim != 2 or wave.shape[1] != 512 or wave.dtype != np.dtype("<c8") or not np.isfinite(wave).all():
            raise ValueError("Invalid measured complex array")
        tags = tuple(label.findtext("SARData/" + k, "") for k in ("L0_burst_id", "L1_burst_id"))
        burst = "/".join(tags) if all(tag.isdigit() for tag in tags) else None
        for obj in label.findall(".//List_of_ships/Ship"):
            center = obj.find("Centroid_Position")
            key = (swath, *(f"{float(center.findtext(k)):.7f}" for k in ("Latitude", "Longitude")))
            identity, cls, confidence = upstream[key]
            if cls not in {"TRUE", "FALSE"}:
                audit[group_index]["unknown_source_records_excluded"] += 1
                continue
            if obj.findtext("Is_Vessel", "").upper() != cls or obj.findtext("Confidence", "").upper() != confidence:
                raise ValueError("Public publisher and source annotations differ")
            if confidence not in {"HIGH", "MEDIUM"}:
                audit[group_index]["low_confidence_records_excluded"] += 1
                continue
            box = obj.find("BoundingBox_RC_Local")
            if box is None:
                continue
            a, b, left, right = library["bounds"](box)
            _, _, focused_left, focused_right = library["bounds"](obj.find("BoundingBox"))
            if (left != focused_left - 1 or right != focused_right - 1):
                raise ValueError("Published range axis changed")
            pulse, distance = (a + b) // 2 - 1, (left + right) // 2
            role = int(cls == "TRUE")
            audit[group_index]["known_high_medium_records_" + str(role)] += 1
            if not eligible_window(wave, pulse, distance, a, b):
                continue
            preference = (min(pulse - 64, wave.shape[0] - pulse - 65, distance - 16, 495 - distance), -int(chip))
            signal = wave[pulse - 64:pulse + 65, distance - 16:distance + 17].copy()
            prior = picked[group_index].get(identity)
            if prior and prior[1] != role:
                raise ValueError("Different roles for one source identity")
            if prior is None or preference > prior[0]:
                picked[group_index][identity] = (preference, role, burst, signal)
    if members != 45 or len(partial) != 1:
        raise ValueError("Original bounded test archive extent did not reproduce")
    complete = dict(picked[0])
    for key, entry in picked[1].items():
        if key not in complete or entry[0] > complete[key][0]:
            complete[key] = entry
    unique_new = {key: row for key, row in picked[1].items() if key not in picked[0]}
    return {"all_45_arrays": list(complete.values()), "first_22_arrays": list(picked[0].values()),
            FRESH: list(unique_new.values())}, [dict(x) for x in audit], len(picked[1].keys() & picked[0].keys())


def metrics(reference, selected, fitted, shift):
    labels = np.array([r[1] for r in selected], dtype=int)
    groups = np.array([r[2] for r in selected], dtype=object)
    values = [reference["feature_sets"](r[3][shift:shift+128], 0.) for r in selected]
    scores = {}
    result = {}
    for name, (predict, cut, _) in fitted.items():
        combined = np.vstack([v[name] for v in values]) if values else None
        s = predict(combined) if values else np.array([])
        scores[name] = s >= cut
        rank = reference["rank_counts"](labels, s)
        rank["auc"] = (rank["wins"] + 0.5 * rank["ties"]) / rank["pairs"] if rank["pairs"] else None
        groups_rank = {}
        for g in sorted(k for k in set(groups) if k is not None):
            use = groups == g
            groups_rank[g] = reference["rank_counts"](labels[use], s[use])
        result[name] = dict(score=threshold_counts(labels, s, cut), rank=rank, known_group_rank=groups_rank)
    for name in MODES[1:]:
        result[name]["fixed_threshold_vs_brightness"] = {
            str(role): {"gained": int(((labels == role) & scores[name] & ~scores["brightness"]).sum()),
                        "lost": int(((labels == role) & ~scores[name] & scores["brightness"]).sum())}
            for role in (0, 1)}
    return result


def main(project, data):
    reference = runpy.run_path(str(MODELS / "study.py"))
    lock = read_json(MODELS / "lock.json")
    fitted, parents, counts = frozen(project, data, reference, lock)
    library = runpy.run_path(str(SOURCE / "study.py"))
    raw, labels, initial, science = public_inputs(library)
    if initial["mother_product"] in parents:
        raise ValueError("Fitting and public author TEST collections intersect")
    upstream, origin = published_roles(project, initial["mother_product"])
    sample, audit, shared = examples(raw, labels, initial, library, upstream)
    result = {name: {str(shift): metrics(reference, rows, fitted, shift) for shift in (0, 1)}
              for name, rows in sample.items()}
    return dict(frozen_models={k: {"threshold": v[1], "model_sha256": v[2]} for k, v in fitted.items()},
                class_training_counts=dict(counts), fitting_acquisitions=len(parents), testing_acquisitions=1,
                testing_product=initial["mother_product"], test_waveforms=45, waveform_receipt=science,
                label_receipt=initial["labels"], public_label_source=origin, selection_audit=audit,
                overlapping_first_22_and_new_ids=shared, scored=result, training_updates_on_test=0,
                formal_scoring_area_km2=0, formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = main(args.project, args.data)
    args.output.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
