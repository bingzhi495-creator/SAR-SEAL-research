"""Package ordinary native and same-pass focused evidence for soft reranking."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_unassociated_reference"))
from same_pass import coordinates, gate_source, mask_at, native

PHASE = native.phase.ARMS.index("phase256")
INCOHERENT = native.phase.ARMS.index("incoherent256")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def focus_features(day, data, rd, aff, inv, scope):
    _, _, paff, pinv, _, focus, plane, origin = native.echo.prior_route.scope_inputs(day, scope, data)
    assert aff == paff and inv.source_crs == pinv.source_crs
    threshold = native.get(PUBLIC / "paired_dense_teacher" / "thresholds.json")["locks"]["focused_teacher"]["cal_recall80"]
    peaks = focus[focus[:, 0] >= threshold]
    avail = mask_at(plane, rd[:, 1:].astype(int) - origin)
    features = np.zeros((len(rd), 2), dtype=float)
    if len(peaks):
        dist = cdist(coordinates(rd[avail], aff, inv), coordinates(peaks, aff, inv))
        best_peak = np.where(dist <= 400, peaks[:, 0] - threshold, 0.).max(axis=1)
        features[avail] = np.column_stack((dist.min(axis=1).clip(0., 800.), best_peak.clip(0., 4.)))
    else:
        features[avail, 0] = 800.
    return avail, features


def admitted(entry, day, scope, data, route, phase_cut):
    rd, _, _, aff, inv, x, support, _, _, _ = entry
    keep = (~support) | (x[:, PHASE] >= phase_cut)
    rd, x, support = rd[keep], x[keep], support[keep]
    avail, matched = focus_features(day, data, rd, aff, inv, scope)
    return dict(calls=rd, x=x, support=support, avail=avail, matched_features=matched,
                fit_avail=support & avail, tight=(rd[:, 0] >= route["compact"]))


def late_bank(data, project):
    scorer, old, route, _ = native.prepare(data, project)
    measured = native.get(PUBLIC / "echo_native_confirmation" / "calibration.json")
    limit = gate_source()(data, project, scorer, old, route, measured)
    scratch = data / HERE.name
    scratch.mkdir(exist_ok=True)
    QA = {}
    for day in native.DAYS:
        _, values = next(native.mask_banks(day, data))
        entry = native.raw_entry(day, values, route, True)
        packed = admitted(entry, day, "full", data, route, limit)
        np.savez_compressed(scratch / f"{day}_rows.npz", **packed)
        QA[day] = dict(original_post_gate_rows=len(packed["calls"]), tight=int(packed["tight"].sum()),
                       joint_support=int(packed["fit_avail"].sum()), focus_supported=int(packed["avail"].sum()))
        print(day, QA[day], flush=True)
    dump(HERE / "bank_receipt.json", dict(dates=QA, retained_original_phase_gate=True,
                                         historical_target_labels_not_used_in_features=True,
                                         formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    late_bank(args.data, args.project)
