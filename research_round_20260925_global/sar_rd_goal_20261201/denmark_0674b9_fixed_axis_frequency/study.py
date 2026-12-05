"""Fixed one-axis scans and exchanged-half residual-frequency checks for public IW2 echoes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREVIOUS = BASE / "denmark_0674b9_sparse_motion_local_transfer"
WIDE = np.arange(-8, 9)
CENTERS = np.array([0, -24, 24, -48, 48])
FOLD = np.arange(-32, 32)
OUTERS = np.r_[-np.arange(12, 60), np.arange(12, 60)]
LAGS = np.arange(-115, 116)
GATE = 8.0


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(name, data):
    target = HERE / name
    body = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if target.exists() and target.read_bytes() != body:
        raise ValueError(f"Non-identical replay found at {target}")
    if not target.exists():
        target.write_bytes(body)
    return sha256(body).hexdigest()


def demodulate(rc, lag, phase, origin, carrier, dr, speed):
    sample = ((lag - origin)/dr)[:, None] + LAGS
    left = np.floor(sample).astype(int)
    if left.min() < 0 or left.max() + 1 >= rc.shape[1]:
        raise ValueError("Predicted sample plus both axes and displaced backgrounds leaves measured support")
    weight = sample - left
    n = np.arange(len(lag))[:, None]
    coherent = rc[n, left]*(1.0 - weight) + rc[n, left + 1]*weight
    return coherent*np.exp(4j*np.pi*carrier/speed*(phase - phase.mean()))[:, None]


def os_plane(samples):
    win = np.hanning(len(samples))[:, None]*samples
    transformed = np.fft.fftshift(np.fft.fft(win, n=64, axis=0), axes=0)
    power = abs(transformed)**2
    valid = np.arange(-56, 57)
    train = power[:, valid[:, None] + OUTERS + 115]
    ordered = np.partition(train, 71, axis=2)[:, :, 71]
    if not np.all(np.isfinite(power)) or not np.all(ordered > 0):
        raise ValueError("Invalid original echo or OS training cells")
    return power[:, valid + 115] / ordered


def values_in(plane, frequency, lag):
    return plane[np.ix_(frequency + 32, lag + 56)]


def compare(scores):
    target, *background = scores
    db = float(10*np.log10(target))
    contrast = float(10*np.log10(target/max(background)))
    return dict(central_db=db, over_strongest_displaced_db=contrast,
                meets_fixed_8=bool(db >= GATE), exceeds_all_four=bool(contrast > 0),
                joint_pass=bool(db >= GATE and contrast > 0))


def scan(plane, frequencies, lags):
    views = [values_in(plane, frequencies, center + lags) for center in CENTERS]
    fitted = [np.unravel_index(v.argmax(), v.shape) for v in views]
    peaks = [float(v[index]) for v, index in zip(views, fitted)]
    f, l = fitted[0]
    return compare(peaks) | {"absolute_peak_doppler_bins": int(abs(frequencies[f])),
                            "absolute_peak_lag_samples": int(abs(lags[l]))}


def nominate(plane):
    return np.array([FOLD[values_in(plane, FOLD, np.array([c])).argmax()] for c in CENTERS])


def holdout(plane, nomination):
    return compare(plane[nomination + 32, CENTERS + 56].tolist())


def evaluate(samples):
    wide_f = os_plane(samples)
    left = os_plane(samples[:32])
    right = os_plane(samples[32:])
    first, last = nominate(left), nominate(right)
    gap = int(abs((first[0] - last[0] + 32) % 64 - 32))
    arms = {
        "frequency_17_single_range": scan(wide_f, WIDE, np.array([0])),
        "range_17_single_frequency": scan(wide_f, np.array([0]), WIDE),
        "folded_frequency_64_single_range": scan(wide_f, FOLD, np.array([0])),
        "fit_first_test_last": holdout(right, first),
        "fit_last_test_first": holdout(left, last),
    }
    diagnostic = dict(half_peak_gap=gap, half_peaks_within_one=gap <= 1,
                      both_exchange_pass=arms["fit_first_test_last"]["joint_pass"] and
                          arms["fit_last_test_first"]["joint_pass"])
    return arms, diagnostic


def synthetic():
    n = np.arange(64)
    rng = np.random.default_rng(56729)
    on_frequency = rng.normal(size=(64, len(LAGS))) + 1j*rng.normal(size=(64, len(LAGS)))
    on_range = on_frequency.copy()
    on_frequency[:, 115] += 12*np.exp(2j*np.pi*5*n/64)
    on_range[:, 115 - 6] += 12
    freq, diag = evaluate(on_frequency)
    dist, _ = evaluate(on_range)
    assert freq["frequency_17_single_range"]["absolute_peak_doppler_bins"] == 5
    assert freq["frequency_17_single_range"]["joint_pass"]
    assert dist["range_17_single_frequency"]["absolute_peak_lag_samples"] == 6
    assert dist["range_17_single_frequency"]["joint_pass"]
    assert diag["both_exchange_pass"] and diag["half_peaks_within_one"]
    control = on_frequency.copy()
    control[:, 115 + 24] += 60*np.exp(2j*np.pi*5*n/64)
    compared, _ = evaluate(control)
    assert compared["folded_frequency_64_single_range"]["meets_fixed_8"]
    assert not compared["folded_frequency_64_single_range"]["joint_pass"]
    return {"positive_frequency_and_lag_controls": True, "stronger_displaced_veto": True,
            "exchanged_half_positive": True}


def aggregate(prior, observations):
    result = {}
    for name in observations[0][0]:
        rows = [a[name] for a, _ in observations]
        counts = {field: sum(row[field] for row in rows)
                  for field in ("meets_fixed_8", "exceeds_all_four", "joint_pass")}
        values = {field+"_min_median_max": prior["quantile"]([row[field] for row in rows])
                  for field in rows[0] if field not in counts}
        result[name] = counts | values
    stable = {name: sum(x[name] for _, x in observations)
              for name in ("both_exchange_pass", "half_peaks_within_one")}
    stable["half_peak_gap_min_median_max"] = prior["quantile"]([x["half_peak_gap"] for _, x in observations])
    return result, stable


def historic_differences(actual, historic):
    if isinstance(historic, dict):
        if actual.keys() != historic.keys():
            raise ValueError("Original 3x3 aggregate schema changed")
        return [d for name, saved in historic.items() for d in historic_differences(actual[name], saved)]
    if isinstance(historic, list):
        if len(actual) != len(historic):
            raise ValueError("Original 3x3 aggregate lengths changed")
        return [d for new, saved in zip(actual, historic) for d in historic_differences(new, saved)]
    if isinstance(historic, float):
        return [abs(actual - historic)]
    if actual != historic:
        raise ValueError("Original 3x3 historical counts changed")
    return []


def prepare(prior, transfer, archive):
    grids, spans, clock = prior["supports_and_clock"](transfer)
    tracks, receipt, position = prior["local_ais"](archive, clock, grids, transfer)
    plan, admitted = prior["admit"](tracks, position, transfer, grids, clock)
    old = prior["read"](PREVIOUS/"prelock.json")
    anonymous = [(g, key, a, b, x.tolist(), y.tolist(), m) for g, key, (a,b,x,y), m in plan]
    replay_hash = sha256(json.dumps(anonymous, separators=(",", ":")).encode()).hexdigest()
    comparable = prior["read"](PREVIOUS/"audit.json")["official_anonymous_AIS_receipt"]
    if len(plan) != 2 or replay_hash != old["anonymous_selected_reference_plan_sha256"] or (
            spans != {g: old["expected_64_pulse_receiver_endpoints"][str(g)] for g in spans}) or (
            admitted != {g: old["admission_by_group"][str(g)] for g in admitted}) or receipt != comparable:
        raise ValueError("Two independent prior-source AIS admissions or official receipts did not reproduce")
    return clock, receipt, plan, admitted


def run(archive):
    synth = synthetic()
    prior = runpy.run_path(str(PREVIOUS/"study.py"))
    transfer = runpy.run_path(str(prior["TRANSFER"]/"transfer.py"))
    clock, reference, plan, admitted = prepare(prior, transfer, archive)
    lock = write("prelock.json", dict(protocol_sha256=digest(HERE/"PROTOCOL.md"),
        executable_sha256=digest(Path(__file__)), prior_reference_prelock_sha256=digest(PREVIOUS/"prelock.json"),
        initial_execution_prelock_sha256=digest(HERE/"initial_prelock.json"),
        old_baseline_float_atol=1e-7,
        prior_motion_summary_sha256=digest(PREVIOUS/"audit.json"), admission_by_group=admitted,
        waveform_rows_ordinal=[695,759], public_waveform_blocks_open_before_commit=0,
        fixed_trial_branch_scored_frequency_bins=[17,1,64], fixed_trial_branch_scored_lags=[1,17,1],
        fixed_displaced_range_lags=CENTERS[1:].tolist(), fixed_Q_db=GATE))
    print("Reference admission and fixed trial plan committed before raw echo.", flush=True)
    nor = runpy.run_path(str(prior["BLIND"]/"detect.py"))
    base = runpy.run_path(str(prior["OLDER"]/"measure.py"))
    dual = runpy.run_path(str(prior["DUAL"]/"replay.py"))
    dan = runpy.run_path(str(prior["MEASURE"]/"measure_iw2.py"))
    production, windows, source = transfer["verified_sources"](dan, nor)
    geo = dan["geo"]
    epoch = dan["src"].EPOCH.timestamp()
    dr = geo.C/(2*geo.FS)
    old_scores = []
    demodulated = []
    for g, key, bound, mid in plan:
        w = windows[g]
        if np.max(abs(w["time"][[0,-1]] + epoch - np.asarray(clock[g]))) > 1e-6:
            raise ValueError("Fixed previously measured Danish receive window changed")
        info, rc = transfer["normalized_range"](geo, production, w)
        check = prior["evaluate"](dual, base, geo, production, info, rc, bound, mid, epoch)
        lag, phase = prior["paths"](base, geo, production, info, bound, mid, epoch)["moving"]
        samples = demodulate(rc, lag, phase, info["nominal_r0"], production["carrier"], dr, geo.C)
        plane = os_plane(samples)
        original = dual["surface"](rc, 0, lag, phase, production["carrier"], info["nominal_r0"], dr, geo.C)
        equal = values_in(plane, dual["DOPPLER"], dual["CENTRES"])
        if not np.allclose(equal, original, rtol=2e-12, atol=1e-12):
            raise ValueError("New FFT grid does not exactly replay the original overlapping 3x3 and controls")
        old_scores.append((g,key,check))
        demodulated.append(samples)
    historic = prior["read"](PREVIOUS/"audit.json")["result"]
    difference = max(historic_differences(prior["summary"](old_scores), historic))
    if difference > 1e-7:
        raise ValueError(f"Original 3x3 historic numeric aggregate max absolute difference {difference:.15g}")
    print(f"Historical aggregate counts match, max absolute float delta {difference:.6g}.", flush=True)
    observations = [evaluate(samples) for samples in demodulated]
    arms, halves = aggregate(prior, observations)
    z = [r for batches in source.values() for r in batches]
    receipt = dict(prelock_sha256=lock, official_archive=reference, previous_exact_and_3x3_reproduced=True,
        old_baseline_max_float_abs_difference=difference,
        public_rf_and_geometry_bytes=sum(x["bytes"] for x in z)+sum(x["bytes"] for x in production["receipts"]),
        verified_echo_objects=sum(x.get("data_class")=="echo" for x in z),
        verified_echo_bytes=sum(x["bytes"] for x in z if x.get("data_class")=="echo"),
        available_reference_count=len(observations), genuine_independent_acquisitions=1,
        native_range_samples_m=dr, native_folded_frequency_spacing_hz=1/(64*production["pri"]),
        frequency_native_dft_resolution_with_32_instead_of_64_hz=1/(32*production["pri"]),
        synthetic_fixed_grid=synth, scan_summary=arms, held_subaperture_summary=halves,
        complete_population_metrics=None, formal_confirmation_scored=False, raw_or_references_persisted=False)
    write("audit.json", receipt)
    print(json.dumps({"scan_summary": arms, "half_summary": halves}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_existing_dma_archive", type=Path)
    run(parser.parse_args().ordinary_existing_dma_archive)
