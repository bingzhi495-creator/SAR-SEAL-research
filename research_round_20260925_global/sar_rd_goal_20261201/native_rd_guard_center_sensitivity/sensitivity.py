"""Measure paired, real range-offset guard sensitivity on the ordinary teacher holdout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Geod
from scipy.fft import fft, fftshift
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = Path(__file__).resolve().parent
TEACHER = HERE.parent / "native_rd_parent_teacher"
sys.path.insert(0, str(TEACHER))
from materialize import HANN, PULSES, ordinary_selected, relative_db
from models import guard_scores
from admit import GROUPS, supported_signal, supported_window


NUMERICS = ("rd_peak_guard_q75", "rd_pool3_guard_q75")
DOSES = (2, 4, 8, 16, 24, 32)
OFFSETS = (0,) + tuple(sign * dose for dose in DOSES for sign in (-1, 1))
HELD = GROUPS["acquisition_held_out"]
GEOD = Geod(ellps="WGS84")
GATE_M = 200.0


def proposal_file(root, day):
    if day == HELD[0]:
        return root / "rolling_proposals/expanded" / day / "private/zero100.json"
    return root / "later_acquisitions" / day / "private/base_zero100.json"


def ordinary_proposal_offsets(row, proposals):
    key = str(row["order"][2])
    if key not in proposals:
        return "no_proposal_chip", {}
    proposal = proposals[key]
    boxes = np.asarray(proposal["boxes"], dtype=float).reshape(-1, 4)
    scores = np.asarray(proposal["scores"], dtype=float)
    if len(boxes) != len(scores):
        raise ValueError("historical proposal boxes and scores differ")
    if not len(boxes):
        return "empty_proposal_chip", {}
    center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    geom, ref_row, ref_col, _, _ = row["anchor"]
    lat, lon = geom.geo(center[:, 1], center[:, 0])
    _, _, distance = GEOD.inv(np.full(len(lon), row["lon"]), np.full(len(lat), row["lat"]), lon, lat)
    eligible = np.flatnonzero(np.isfinite(distance) & np.isfinite(scores) & (distance <= GATE_M))
    if not len(eligible):
        return "no_proposal_within_gate", {}
    nearest = eligible[np.argmin(distance[eligible])]
    largest = eligible[np.argmax(scores[eligible])]
    offsets = {}
    for name, idx in (("nearest", nearest), ("largest_original_score", largest)):
        offsets[name] = (float(distance[idx]), float(center[idx, 0] - ref_col),
                         float(geom.pulse(center[idx, 1]) - geom.pulse(ref_row)))
    return "proposal_within_gate", offsets


def guard_at(source, geom, row, col):
    bounds = supported_window(geom, row, col, PULSES)
    if bounds is None:
        return np.full(len(NUMERICS), np.nan)
    native = source[bounds[0]]
    if not supported_signal(native):
        return np.full(len(NUMERICS), np.nan)
    power = np.square(np.abs(fftshift(fft(native.astype(np.complex128) * HANN, axis=0, norm="ortho"), axes=0)))
    return guard_scores(relative_db(power)[None, ...])[:, 0]


def measure_windows(row, metadata=None):
    metadata = metadata or {}
    geom, raw_row, raw_col, raw_path, _ = row["anchor"]
    source = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    scores = np.stack([guard_at(source, geom, raw_row, raw_col + shift) for shift in OFFSETS])
    anchor_shift = {}
    for name, (_, x, pulses) in metadata.items():
        y = pulses / geom.slope
        anchor_shift[name] = np.stack([guard_at(source, geom, raw_row + row_shift, raw_col + col_shift)
                                      for row_shift, col_shift in ((0, x), (y, 0), (y, x))])
    return scores, anchor_shift


def metrics(values, truth, threshold):
    true = truth == 1
    nonship = ~true
    if not true.any() or not nonship.any():
        return None
    chosen = values >= threshold
    tp = int((chosen & true).sum())
    fp = int((chosen & nonship).sum())
    return dict(tp=tp, fp=fp, ship=int(true.sum()), explicit_nonship=int(nonship.sum()),
                recall=float(tp / true.sum()), precision=float(tp / (tp + fp)) if tp + fp else None,
                ap=float(average_precision_score(truth, values)), auc=float(roc_auc_score(truth, values)))


def describe_dose(dose, joined, truth, thresholds):
    left, right = OFFSETS.index(-dose), OFFSETS.index(dose)
    use = np.isfinite(joined[:, [0, left, right], :]).all(axis=(1, 2))
    base, below, above = (joined[use, pos] for pos in (0, left, right))
    roles = truth[use]
    result = {"paired_ship": int((roles == 1).sum()), "paired_explicit_nonship": int((roles == 0).sum()), "guard": {}}
    for k, name in enumerate(NUMERICS):
        changes = (below[:, k] + above[:, k]) * 0.5 - base[:, k]
        result["guard"][name] = {
            "reference_center_on_same_rows": metrics(base[:, k], roles, thresholds[k]),
            "minus_range": metrics(below[:, k], roles, thresholds[k]),
            "plus_range": metrics(above[:, k], roles, thresholds[k]),
            "median_change_db": {label: float(np.median(changes[roles == n])) if (roles == n).any() else None
                                 for n, label in ((1, "ship"), (0, "explicit_nonship"))},
        }
    return result


def proposal_summary(items):
    status = Counter(item["proposal_state"] for item in items)
    receipt = {"status": dict(status)}
    for key in ("nearest", "largest_original_score"):
        rows = np.asarray([item["metadata_offsets"][key] for item in items if key in item["metadata_offsets"]],
                          dtype=float).reshape(-1, 3)
        if not len(rows):
            receipt[key] = None
            continue
        receipt[key] = {"n": len(rows), "ground_distance_m_p25_p50_p75_p90": np.quantile(rows[:, 0], [.25, .5, .75, .9]).tolist(),
                        "abs_slant_columns_p25_p50_p75_p90": np.quantile(abs(rows[:, 1]), [.25, .5, .75, .9]).tolist(),
                        "abs_azimuth_pulses_p25_p50_p75_p90": np.quantile(abs(rows[:, 2]), [.25, .5, .75, .9]).tolist(),
                        "slant_within_offset_magnitudes": {str(n): int((abs(rows[:, 1]) <= n).sum()) for n in DOSES}}
    return receipt


def historical_proposal_center_summary(observations, cuts):
    output = {}
    views = ("reference_center", "range_only", "azimuth_only", "actual_proposal_center")
    for arm in ("nearest", "largest_original_score"):
        choices = [r for r in observations if arm in r["from_historical_proposal"]]
        values = np.stack([np.vstack((r["measured"][0], r["from_historical_proposal"][arm])) for r in choices])
        labels = np.asarray([r["label"] for r in choices])
        used = np.isfinite(values).all(axis=(1, 2))
        y = labels[used]
        output[arm] = {"proposals_within_gate": len(choices), "common_measured_ship": int((y == 1).sum()),
                       "common_measured_explicit_nonship": int((y == 0).sum()),
                       "guard": {name: {view: metrics(values[used, j, k], y, cuts[k])
                                        for j, view in enumerate(views)} for k, name in enumerate(NUMERICS)}}
    return output


def run(root, data):
    rows, _ = ordinary_selected(root, data)
    held = [row for row in rows if row["day"] in HELD]
    lock = json.loads((TEACHER / "threshold_lock.json").read_bytes())
    cuts = np.asarray([lock["arms"][name]["threshold"] for name in NUMERICS])
    if lock["holdout_used_for_choice"] or len(held) != 156:
        raise ValueError("threshold lock or held scope changed")
    observations = []
    for day in HELD:
        proposals = json.loads(proposal_file(root, day).read_bytes())
        for row in held:
            if row["day"] == day:
                state, offsets = ordinary_proposal_offsets(row, proposals)
                measured, actual = measure_windows(row, offsets)
                observations.append(dict(day=day, label=row["label"], proposal_state=state,
                                         metadata_offsets=offsets, measured=measured, from_historical_proposal=actual))
    scores = np.stack([row["measured"] for row in observations])
    y = np.asarray([row["label"] for row in observations], dtype=np.int8)
    centered = {name: metrics(scores[:, 0, k], y, cuts[k]) for k, name in enumerate(NUMERICS)}
    if not np.isfinite(scores[:, 0]).all() or [(centered[arm]["tp"], centered[arm]["fp"]) for arm in NUMERICS] != [(104, 22), (116, 32)]:
        raise ValueError("reference-centered guards failed to reproduce the original fixed working points")
    all_supported = np.isfinite(scores).all(axis=(1, 2))
    return {"input": "ordinary teacher holdout, same real source chip chosen by admission",
            "formal_data_read": False, "candidate_cache_written": False, "learned_models_trained": False,
            "holdout": dict(ship=int((y == 1).sum()), explicit_nonship=int((y == 0).sum())),
            "range_geometry": "integer columns, 128 recorded pulses and 33 recorded columns, unshifted slow-time window",
            "thresholds_unchanged": dict(zip(NUMERICS, cuts.tolist())),
            "old_center_full_scope": centered,
            "candidate_metadata": {"nominal_gate_m": GATE_M,
                                   "note": "ordinary top-100 zero-floor proposals; nearest and highest within gate are retrospective associations per selected crop",
                                   "all": proposal_summary(observations),
                                   "ship": proposal_summary([r for r in observations if r["label"]]),
                                   "explicit_nonship": proposal_summary([r for r in observations if not r["label"]])},
            "same_rows_at_historical_proposal_centers": historical_proposal_center_summary(observations, cuts),
            "paired_by_dose": {str(dose): describe_dose(dose, scores, y, cuts) for dose in DOSES},
            "common_support_all_offsets": {str(dose): describe_dose(dose, scores[all_supported], y[all_supported], cuts)
                                           for dose in DOSES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    result = run(args.project, args.data)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
