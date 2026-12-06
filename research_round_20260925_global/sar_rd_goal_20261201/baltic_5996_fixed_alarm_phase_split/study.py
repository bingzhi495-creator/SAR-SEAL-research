"""Replay the high-score native Baltic alarms and diagnose their fixed RD peaks."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "baltic_5996_two_group_blind"
GROUP = 31
CAP = 40_702_873
FILES = ("lock.json", "features.json", "results.json")


def half_metrics(first, last):
    a, b = np.abs(first), np.abs(last)
    scale = np.maximum(a, b)
    return (np.minimum(a, b) / np.maximum(scale, np.finfo(float).tiny),
            (np.abs(first + last) / np.maximum(a + b, np.finfo(float).tiny)) ** 2)


class PeakTrace:
    """Intercept the original RD correlation only, retaining its exact arithmetic."""
    def __init__(self):
        self.arms = []

    def __getattr__(self, key):
        return getattr(np, key)

    def einsum(self, equation, values, phase, bank):
        if equation != "npa,np,pd->nad":
            raise ValueError("Unexpected original RD projection contract")
        original = np.einsum(equation, values, phase, bank)
        peaks = np.argmax(abs(original).reshape(len(original), -1), axis=1)
        r, k = np.unravel_index(peaks, original.shape[1:])
        idx = np.arange(len(values))
        time = np.arange(values.shape[1])
        line = values[idx, :, r] * phase
        bins = np.stack((k, np.maximum(k-1, 0), np.minimum(k+1, bank.shape[1]-1)))
        applied = line[None, ...] * bank[time[None, None, :], bins[:, :, None]]
        mid = values.shape[1] // 2
        first, last = applied[..., :mid].sum(-1), applied[..., mid:].sum(-1)
        if not np.allclose(first[0] + last[0], original[idx, r, k], rtol=1e-11, atol=1e-10):
            raise ValueError("Half-window amplitudes do not reconstruct the parent peaks")
        balance, coherent = half_metrics(first, last)
        self.arms.append({"bins": k-2, "range_lags": r-1,
                          "power": np.abs(first+last)**2, "balance": balance, "coherent": coherent})
        return original


def match_unique(points, facilities, limit):
    nearby = cdist(points, facilities) <= limit
    if (nearby.sum(0) > 1).any() or (nearby.sum(1) > 1).any():
        raise ValueError("Ambiguous one-to-one diagnostic join")
    return nearby.any(1)


def role_counts(observations, members):
    bins, balance, agreement = observations
    roles = {}
    masks = {
        "both_clocks_peak_bin_zero": (bins == 0).all(0),
        "both_clocks_peak_bin_within_one": (abs(bins) <= 1).all(0),
        "both_clocks_half_balance_ge_half": (balance >= .5).all(0),
        "both_clocks_half_coherent_ge_075": (agreement >= .75).all(0),
    }
    masks["strong_stationary_gate"] = (masks["both_clocks_peak_bin_zero"]
                         & masks["both_clocks_half_balance_ge_half"]
                         & masks["both_clocks_half_coherent_ge_075"])
    for label, select in members.items():
        roles[label] = {"alarm_count": int(select.sum()),
                        "matching_each_rule": {k: int((mask & select).sum()) for k, mask in masks.items()},
                        "peak_bin_histograms_by_clock": [np.bincount(row[select] + 2, minlength=5).tolist()
                                                          for row in bins],
                        "minimum_half_balance_median": float(np.median(balance[:, select].min(0))),
                        "minimum_half_coherence_median": float(np.median(agreement[:, select].min(0)))}
    return roles


def run(output):
    parent = runpy.run_path(str(BASE / "run.py"))
    pilot = runpy.run_path(str(parent["PILOT"] / "scan.py"))
    reader_api = runpy.run_path(str(parent["BUFFER"] / "validate_bursts.py"))
    stamp, load = parent["stamp"], parent["load"]

    def save(name, data):
        with (output / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return stamp(output / name)

    attrs, headers, plans = parent["get_geometries"](pilot)
    current = plans[GROUP]
    source_cap = load(ROOT / "baltic_rf_free_coverage" / "coverage.json")
    earlier = load(ROOT / "baltic_sea_chunk_support" / "chunk_support.json")
    group = next(row for row in source_cap["groups"] if row["group"] == GROUP)
    stock = reader_api["inventory"](reader_api["Reader"](), GROUP, earlier, group)
    assert len(stock) == 128 and sum(stock.values()) == CAP
    lock = save("lock.json", {"protocol_sha256": stamp(HERE / "PROTOCOL_ZH.md"),
                              "code_sha256": stamp(Path(__file__)),
                              "parent_scan_code_sha256": stamp(parent["PILOT"] / "scan.py"),
                              "old_blind_receipt_sha256": stamp(BASE / "blind_group31.json"),
                              "original_cell_plan_sha256": current[-1]["cell_plan_sha256"],
                              "intended_wave_bytes": CAP, "original_gate_dB": 10,
                              "strong_stationary_gate": {"both_zero": True, "half_balance": .5,
                                                         "half_coherence": .75}})
    print("Geometry, original receiver budget and diagnostic fixed", flush=True)
    raw, receipts = reader_api["acquire"](GROUP, group, stock, 8)
    assert all(receipts[key]["state"] == "read_decoded" and receipts[key]["bytes"] == stock[key] for key in stock)
    h = headers[GROUP][0]
    fs = pilot["model"].FS
    time = np.arange(round(fs*h["tx_pulse_length"])) / fs
    chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*time + .5*h["tx_ramp_rate"]*time*time)) / np.sqrt(len(time))
    rc, support, _ = reader_api["compress"](raw, np.ones(len(raw), bool), chirp)
    del raw
    assert bool(support.all())
    del support
    trace = PeakTrace()
    with patch.dict(pilot["scan"].__globals__, Y0=0, np=trace):
        db = pilot["scan"](current, attrs, headers[GROUP], rc)
    del rc
    _, alarms, original = parent["summary"](pilot, db, current)
    saved = load(BASE / "blind_group31.json")["aggregate"]
    if any(original[key] != saved[key] for key in original):
        raise ValueError("The original full candidate receipt did not reproduce")
    a, b = alarms
    if len(a) != 6 or set(a) != set(b):
        raise ValueError("Expected six identical high-score cells between the clock hypotheses")
    power, balance, coherent = (np.asarray([v[key][:, a] for v in trace.arms])
                               for key in ("power", "balance", "coherent"))
    bins = np.asarray([v["bins"][a] for v in trace.arms])
    lag = np.asarray([v["range_lags"][a] for v in trace.arms])
    valid_wrong = np.stack((bins > -2, bins < 2), axis=1)
    control = (power[:, :1, :] > power[:, 1:, :]) & valid_wrong
    features = save("features.json", {"lock_sha256": lock, "before_reference": True, "fixed_alarm_count": len(a),
        "original_candidate_commitment_sha256": original["candidate_array_nonlocation_commitment_sha256"],
        "anonymous_measurement_sha256": sha256(np.concatenate([bins.ravel(), lag.ravel(),
            balance.ravel(), coherent.ravel(), power.ravel()]).astype("<f8").tobytes()).hexdigest()})

    notice = pilot["previous"]["PRIMARY"]
    date = "in_force_2025_07_24"
    _, stations, legal = notice["notice"]((date, notice["NOTICES"][date]))
    fixed = np.asarray([pilot["src"].GEO.equal_area(p.x,p.y) for p in stations])
    inside = set(map(tuple, current[0]))
    fixed = fixed[np.array([tuple(cell) in inside for cell in np.floor(fixed/500).astype(int)])]
    if len(fixed) != 10:
        raise ValueError("The fixed official source cohort changed")
    matched = match_unique(current[1][a], fixed, 500)
    if matched.sum() != 2:
        raise ValueError("The same previously published spatial associations did not reproduce")
    members = {"near_fixed_reference": matched, "other_identity_unverified": ~matched}
    stats = role_counts((bins, balance[:,0], coherent[:,0]), members)
    save("results.json", {"features_sha256": features, "by_role": stats, "legal_source": legal,
        "candidate_coincident_at_500m": int(matched.sum()), "wave_bytes": CAP, "wave_object_count": len(receipts),
        "conditioned_area_km2": original["actual_conditional_survey_km2"],
        "adjacent_frequency_original_peak_stronger_cases": control.sum(-1).tolist(),
        "adjacent_frequency_available_cases": valid_wrong.sum(-1).tolist(),
        "original_detector_byte_commitments_match": True, "formal_confirmation_scored": False})
    print(stats, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    if opts.verify:
        with TemporaryDirectory(prefix="replay_", dir=HERE) as work:
            where = Path(work)
            run(where)
            result = {}
            for name in FILES:
                own, fresh = (p.joinpath(name).read_bytes() for p in (HERE, where))
                if own != fresh:
                    raise ValueError("Independent receipt changed: " + name)
                result[name] = sha256(own).hexdigest()
        (HERE / "verification.json").write_text(json.dumps({"byte_exact": result}, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
    else:
        run(HERE)
