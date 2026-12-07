"""Shift fixed-center real OpenSAR windows without changing calibration or choosing chips."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE_DIR = PUBLIC / "opensar_iw3_exposure_weighting"
BASE = runpy.run_path(str(BASE_DIR / "study.py"))
GEO = BASE["GEO"]
INTAKE = GEO["INTAKE"]
PROTOCOL_SHA = "d811bacae870d9b454e2a76fd8acf7c313733d98bbcf69d946017ab18251e691"
CALIBRATION_SHA = "b459a1365b3697f6beb1d7778313db46622691dfd40d8390dba8698b3edd5f48"
ARMS = ("equal_object", "brightness", "zero", "average")
POSITIONS = {"nominal": (0, 0), "pulse_minus4": (-4, 0), "pulse_plus4": (4, 0),
             "range_minus2": (0, -2), "range_plus2": (0, 2)}


def known_labels(label, catalogue, product, swath):
    result = []
    for item in label.findall(".//List_of_ships/Ship"):
        center = item.find("Centroid_Position")
        key = INTAKE["label_key"](product, swath, center.findtext("Latitude"), center.findtext("Longitude"))
        listed = catalogue.get(key)
        if listed is not None:
            recorded = item.findtext("Is_Vessel", "").upper(), item.findtext("Confidence", "").upper()
            if listed[1:] != recorded:
                listed = None
        result.append((item, listed))
    return result


def fixed_windows(raw, geometry, center, original):
    pulse, column = np.floor(np.array([geometry.pulse(center[0]), center[1]]) + 0.5).astype(int)
    low_pulse, high_pulse = pulse - 64, pulse + 63
    low_col, high_col = column - 16, column + 16
    nominal = raw[low_pulse:high_pulse + 2, low_col:high_col + 1]
    if nominal.shape != (129, 33) or nominal.tobytes() != original.tobytes():
        raise ValueError("Nominal plus-one 129×33 windows must agree byte for byte with the frozen replay")
    windows = {}
    failures = {}
    for name, (dp, dc) in POSITIONS.items():
        rows = np.arange(low_pulse + dp, high_pulse + dp + 1)
        cols = np.arange(low_col + dc, high_col + dc + 1)
        if rows[0] < 0 or rows[-1] >= raw.shape[0] or cols[0] < 0 or cols[-1] >= raw.shape[1]:
            failures[name] = "outside_stored_chip"
            continue
        if not geometry.valid(rows[:, None], cols[None, :]).all():
            failures[name] = "outside_safe_valid_support"
            continue
        values = raw[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        if not np.isfinite(values).all():
            failures[name] = "nonfinite_values"
            continue
        if not INTAKE["supported"](values):
            failures[name] = "all_zero_row_or_column"
            continue
        windows[name] = values
    bounds = (low_pulse - 4, high_pulse + 4, low_col - 2, high_col + 2)
    return windows, failures, bounds


def read_common(project, data, records):
    from rc_geolocation import ChipGeometry

    crop = runpy.run_path(str(PUBLIC / "native_rd_crop_classification/prepare.py"))
    paths = crop["native_locations"](project, data)
    labels = INTAKE["label_map"](project)
    catalogue = INTAKE["reference_catalog"](project, {r.product for r in records})
    safe = project / "engineering_local/safe_annotations"
    audited = []
    chosen_chips = set()
    for r in records:
        label = labels[r.chip]
        raw, geometry = INTAKE["native_input"](paths[r.chip], r.chip, label,
                                               ChipGeometry.from_metadata, safe)
        neighbors = known_labels(label, catalogue, r.product, r.swath)
        candidates = [item for item, entry in neighbors if entry is not None and entry[0] == r.identity]
        if len(candidates) != 1:
            raise ValueError("Could not uniquely recover the originally chosen label in its own chip")
        item, = candidates
        center = INTAKE["center_of"](item)
        windows, failures, bounds = fixed_windows(raw, geometry, center, r.signal)
        if "nominal" in failures:
            raise ValueError("Original common nominal support cannot disappear")
        contaminated = not r.role and INTAKE["overlaps_other_role"](item, neighbors, geometry, bounds)
        features = None
        if not failures and not contaminated:
            features = {name: (r.product, r.swath, r.role, BASE["callback"](signal, r.rate_bins))
                        for name, signal in windows.items()}
        chosen_chips.add(r.chip)
        audited.append((r, features, failures, contaminated))
    return audited, len(chosen_chips)


def metrics(values, y, cutoff, baseline):
    kept = values >= cutoff
    return {**GEO["summarize"](y, values, cutoff), "paired_change_vs_common_nominal": GEO["changes"](y, baseline, kept)}


def scope(entries, state, thresholds, baseline_by_arm):
    common = [(record, features) for record, features, _, _ in entries if features is not None]
    counts = {}
    for role, label in ((1, "ship"), (0, "nonship")):
        eligible = [(features, miss, contamination) for r, features, miss, contamination in entries if r.role == role]
        counts[label] = {"eligible_both_centers": len(eligible),
                         "common_five_positions": sum(features is not None for features, _, _ in eligible),
                         "only_shift_support_failed": sum(bool(miss) and not flag for _, miss, flag in eligible),
                         "only_expanded_nonship_box_overlap": sum(not miss and flag for _, miss, flag in eligible),
                         "both_conditions_failed": sum(bool(miss) and flag for _, miss, flag in eligible),
                         "support_failures_by_position": {name: dict(Counter(miss[name] for _, miss, _ in eligible
                                                                             if name in miss))
                                                          for name in POSITIONS}}
    result = {"support": counts, "nominal_full_two_center_group": baseline_by_arm, "arms": {}}
    if not common:
        return result
    y = np.array([bool(r.role) for r, _ in common])
    readouts = {name: BASE["score"]([record[name] for _, record in common], *state) for name in POSITIONS}
    for arm in ARMS:
        cutoff = thresholds[arm]["thresholds"]["5"]
        scores = {name: value[arm].mean(axis=0) for name, value in readouts.items()}
        frozen = scores["nominal"] >= cutoff
        matrix = np.stack(list(scores.values()))
        scores["maximum_five"] = matrix.max(axis=0)
        scores["minimum_five"] = matrix.min(axis=0)
        result["arms"][arm] = {name: metrics(values, y, cutoff, frozen) for name, values in scores.items()}
    return result


def check_baseline(state, thresholds, rows, old):
    formatted = [r.features(BASE["callback"]) for r in rows]
    y = np.array([bool(r.role) for r in rows])
    scored = BASE["score"](formatted, *state)
    summaries = {arm: GEO["summarize"](y, scored[arm].mean(axis=0), thresholds[arm]["thresholds"]["5"])
                 for arm in ARMS}
    if any(result != old[name]["locked"]["5"] for name, result in summaries.items()):
        raise ValueError("Nominal predictions did not reproduce the published frozen operating counts")
    return summaries


def study(project, data, out):
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Protocol SHA256 mismatch")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="opensar_center_lock_") as folder:
        lock = Path(folder) / "calibration.json"
        state, thresholds, signature, cohort = BASE["calibration"](project, data, lock)
        if signature != CALIBRATION_SHA or lock.read_bytes() != (BASE_DIR / "calibration.json").read_bytes():
            raise ValueError("Validation lock did not reproduce byte for byte")
    records = [r for r in cohort.original + cohort.added if r.product[-4:] in GEO["HOLD"] and r.both_centers_observed]
    previous = json.loads((BASE_DIR / "receipt.json").read_bytes())["results"]
    baseline = {mother: {swath: check_baseline(state, thresholds, [r for r in records if r.product.endswith(mother)
                                                                 and (swath == "all" or r.swath == "3")],
                                             previous[mother][swath]["0"])
                         for swath in ("all", "IW3")} for mother in sorted(GEO["HOLD"])}
    measured, chips = read_common(project, data, records)
    results = {mother: {swath: scope([entry for entry in measured if entry[0].product.endswith(mother)
                                     and (swath == "all" or entry[0].swath == "3")], state, thresholds,
                                    baseline[mother][swath]) for swath in ("all", "IW3")}
               for mother in sorted(GEO["HOLD"])}
    enough = all(by_swath["IW3"]["support"]["ship"]["common_five_positions"] >= 8
                 and by_swath["IW3"]["support"]["nonship"]["common_five_positions"] >= 10
                 for by_swath in results.values())
    compatible = None
    if enough:
        compatible = {arm: [name for name in POSITIONS if name != "nominal" and all(
            results[m]["IW3"]["arms"][arm][name]["fp"] < results[m]["IW3"]["arms"][arm]["nominal"]["fp"]
            and results[m]["IW3"]["arms"][arm][name]["paired_change_vs_common_nominal"]["ship"]["loss"] == 0
            for m in results)] for arm in ARMS}
    receipt = {"protocol_sha256": PROTOCOL_SHA, "calibration_sha256": signature,
               "checks": {"old_frozen_nominal_summaries_reproduced": 16, "nominal_plus_one_byte_checks": len(records),
                          "chosen_chips_reread": chips, "test_training_updates": 0, "network_bytes": 0,
                          "formal_scored_water_km2": 0},
               "registered_support_adequate_both_iw3": enough,
               "fixed_shifts_with_strictly_lower_nonship_and_no_original_ship_loss_in_both_iw3": compatible,
               "results": results}
    BASE["dump"](out / "receipt.json", receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study(args.project, args.data, args.out)
