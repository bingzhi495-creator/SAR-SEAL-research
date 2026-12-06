"""Measure Doppler residual on disjoint windows at fixed physical anchors."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "observed_motion_phase"))
from measure import interpolation, rates, read_historical, signal

FREQUENCY_STEP = .1
ANCHOR = np.arange(673, 737)
BLOCKS = tuple(np.arange(start, start + 336) for start in (0, 337, 737, 1074))
MODELS = ("historical", "static", "opposite", "rotate_left", "rotate_right")
METRICS = ("step", "clock_deviation", "predicted_span", "observed_span", "min_coherence",
           "predicted_span_m_equivalent", "half_diff", "half_diff_m_equivalent")


def peak(trace, times):
    taper = np.hanning(len(trace))
    t = times - times[0]
    grid = np.linspace(-80., 80., 1601)
    spectrum = np.exp(-2j * np.pi * grid[:, None] * t[None, :]) @ (taper * trace)
    power = abs(spectrum) ** 2
    j = int(np.argmax(power))
    edge = j in (0, len(grid)-1)
    energy = np.sum(taper * abs(trace) ** 2)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Invalid measured energy")
    refine = 0.
    if not edge:
        left, center, right = np.log(np.maximum(power[j-1:j+2], np.finfo(float).tiny))
        if left + right < 2 * center:
            refine = np.clip(.5 * (left - right) / (left - 2 * center + right), -.5, .5)
    hz = grid[j] + refine * FREQUENCY_STEP
    phasor = np.exp(-2j * np.pi * hz * t)
    return float(hz), float(abs(np.sum(taper * trace * phasor)) ** 2 / (taper.sum() * energy)), bool(edge)


def slope(x, t):
    weight = np.hanning(len(t))
    centered = t - np.average(t, weights=weight)
    return float(np.sum(weight * centered * x) / np.sum(weight * centered ** 2))


def leave_out(measured, model):
    raw = measured - model
    error = [v - np.median(np.delete(raw, i)) for i, v in enumerate(raw)]
    return float(np.sqrt(np.mean(np.square(error))))


def quantiles(v):
    return np.quantile(v, (0, .25, .5, .75, 1)).tolist() if len(v) else None


def read_contact(site):
    rc, t, cfg = signal(site.group)
    if len(t) != 1410:
        raise ValueError("Unexpected native pulse support")
    step, intercept = np.polyfit(np.arange(len(t)), t, 1)
    if not (5e-4 < step < 7e-4) or not np.all(np.diff(t) > 0):
        raise ValueError("Unexpected published pulse clock")
    paths, _ = rates(site, t)
    d = paths["static"]
    offset = np.arange(-3, 4)
    address = (d - cfg["physical_range_origin_s"]) * cfg["fs"]
    samples, supported = interpolation(rc, ANCHOR, address[ANCHOR][None, :] + offset[:, None])
    if not supported.all():
        return None
    carrier = cfg["carrier_hz"]
    phase = np.exp(2j * np.pi * carrier * (d - np.mean(d[ANCHOR])))
    choice = offset[np.argmax(abs((samples * phase[ANCHOR]) @ np.hanning(len(ANCHOR))) ** 2)]
    signal_trace, supported = interpolation(rc, np.arange(len(t)), address + choice)
    if not supported.all():
        return None
    trace = signal_trace * phase
    windows = [peak(trace[idx], t[idx]) for idx in BLOCKS]
    halves = [[peak(trace[half], t[half]) for half in np.array_split(idx, 2)] for idx in BLOCKS]
    half_diff = np.asarray([abs(a[0] - b[0]) for a, b in halves])
    observed = np.asarray([r[0] for r in windows])
    coherence = min(r[1] for r in windows)
    edge = sum(r[2] for r in windows)
    predicted = {
        name: np.asarray([slope((-carrier * (model - d))[idx], t[idx]) for idx in BLOCKS])
        for name, model in paths.items()
    }
    truth = predicted["historical"]
    unit = abs(site.jac[1] @ site.along_en) * carrier / 299792458.
    return dict(step=step, clock_deviation=float(np.max(abs(t - (intercept + step * np.arange(len(t)))))),
                predicted_span=float(np.ptp(truth)), observed_span=float(np.ptp(observed)),
                half_diff=half_diff.tolist(), half_diff_m_equivalent=(half_diff / unit).tolist(),
                predicted_span_m_equivalent=float(np.ptp(truth) / unit), min_coherence=coherence,
                edge=edge, strict=bool(not edge and not any(r[2] for pair in halves for r in pair)
                                         and coherence >= .1 and half_diff.max() <= .5),
                rmse={name: leave_out(observed, v) for name, v in predicted.items()},
                sign=bool(np.sign(observed[-1] - observed[0]) == np.sign(truth[-1] - truth[0])))


def aggregate(rows):
    summary = {}
    for key in METRICS:
        v = [row[key] for row in rows]
        if key.startswith("half_diff"):
            v = [x for group in v for x in group]
        summary[key] = quantiles(v)
    rmse = [r["rmse"] for r in rows]
    improvements = [r["static"] - r["historical"] for r in rmse]
    return dict(n=len(rows), quantiles_min_q25_q50_q75_max=summary,
                loo_rmse_hz={name: quantiles([r[name] for r in rmse]) for name in MODELS},
                static_minus_historical_rmse_hz=quantiles(improvements),
                historical_lower_than_static=sum(x > 1e-9 for x in improvements),
                historical_strict_best=sum(r["historical"] + 1e-9 < min(r[n] for n in MODELS[1:]) for r in rmse),
                true_drift_sign=sum(r["sign"] for r in rows), floor_or_ceiling_peaks=sum(r["edge"] for r in rows),
                max_half_disagreement_larger_than_truth_span=
                    sum(max(r["half_diff"]) > r["predicted_span"] for r in rows))


def run():
    _, vessels, _, metadata = read_historical()
    all_rows, main_rows = [], []
    missing = 0
    for captures in vessels.values():
        views = [read_contact(s) for s in sorted(captures, key=lambda s: s.utc)]
        usable = [v for v in views if v is not None]
        missing += len(views) - len(usable)
        all_rows.extend(usable)
        main_rows.extend(usable[:1])
    if len(vessels) != 14 or metadata["usable_burst_records"] != 16 or len(all_rows) + missing != 16:
        raise ValueError("Unexpected historical cohort")
    return dict(protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                pulse_windows={"anchor": [673, 736], "quarter": [[int(x[0]), int(x[-1])] for x in BLOCKS]},
                known_reference_vessels=14, burst_contacts=16, missing_wave_support=missing,
                first_usable_per_vessel=aggregate(main_rows), all_contacts=aggregate(all_rows),
                high_consistency_primary_subset=aggregate([r for r in main_rows if r["strict"]]),
                formal_confirmation_scored=False, optimization_updates=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    out = HERE / "results.json"
    args = parser.parse_args()
    if out.exists() != args.verify:
        parser.error("Check for an existing result")
    result = (json.dumps(run(), indent=2, allow_nan=False) + "\n").encode("utf8")
    checksum = sha256(result).hexdigest()
    if args.verify:
        if out.read_bytes() != result:
            raise ValueError("Independent replay differs")
        proof = {"exact_sha256": checksum, "formal_confirmation_scored": False}
        (HERE/"verification.json").write_bytes((json.dumps(proof, indent=2)+"\n").encode("utf8"))
    else:
        out.write_bytes(result)
    print("Scientific results SHA-256:", checksum, flush=True)


if __name__ == "__main__":
    main()

