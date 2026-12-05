"""Replay Norway's fixed native peaks and compare two signal measurements with shams."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PRIOR = BASE / "norway_06685c_blind_OS_CFAR"
CHART = BASE / "norway_06685c_chart_controls"
CHART_JOIN = BASE / "norway_06685c_blind_chart_match" / "replay_match.py"
HELPERS = BASE / "norway_06685c_blind_duplicate_burden" / "audit_duplicates.py"
EXPECTED_BLIND = "cb51289f9d4272b0f54b5f0acf60b75e8df7b99838e42c02b175db8518fde26a"
AREA = 904.875
N = 64
RANK = 72
HANN = np.hanning(N).astype(np.float32)[:, None]
HALF = N // 2
PHASE_CUTOFF = float(np.sqrt(0.5))
SHAM_SHIFT = 8
RANGE_OFFSETS = np.r_[0, -np.arange(12, 60), np.arange(12, 60)]
RANGE_INDICES = {int(j): i for i, j in enumerate(RANGE_OFFSETS)}
FOURIER = np.exp(-2j * np.pi * (np.arange(N)[:, None] - HALF) * np.arange(N)[None, :] / N)


def consistency(a, b):
    den = abs(a) ** 2 + abs(b) ** 2
    return float(2 * (a * np.conj(b)).real / den) if den else 0.


def split_coefficients(measured, k):
    return (
        FOURIER[k, :HALF] @ measured[:HALF],
        FOURIER[k, HALF:] @ measured[HALF:],
        FOURIER[(k + SHAM_SHIFT) % N, HALF:] @ measured[HALF:],
    )


def synthetic_tone_check():
    k = 21
    tone = np.conj(FOURIER[k]) * HANN[:, 0]
    a, b, shift = split_coefficients(tone, k)
    compare = np.fft.fftshift(np.fft.fft(tone))[k]
    out = dict(aligned_signed_consistency=consistency(a, b),
               wrong_frequency_signed_consistency=consistency(a, shift),
               full_fourier_absolute_error=float(abs(a + b - compare)))
    if (out["aligned_signed_consistency"] <= PHASE_CUTOFF
            or out["wrong_frequency_signed_consistency"] >= PHASE_CUTOFF
            or out["full_fourier_absolute_error"] > 1e-12):
        raise ValueError("Synthetic coherent-tone fixture does not separate the fixed control")
    return out


def measure_one(rc, start, k, r, disk_r, disk_f):
    centre = rc[start:start + N, r] * HANN[:, 0]
    a, b, z = split_coefficients(centre, k)
    full = np.fft.fftshift(np.fft.fft(centre))[k]
    error = float(abs(a + b - full) / max(abs(full), 1.))
    split = {"phase_same_bin": consistency(a, b), "phase_shifted_8_bins_sham": consistency(a, z)}
    if min(r + RANGE_OFFSETS) < 0 or max(r + RANGE_OFFSETS) >= rc.shape[1]:
        return None, split, error
    measured = rc[start:start + N, r + RANGE_OFFSETS] * HANN
    offsets = np.array([0, -16, -12, -8, -4, 4, 8, 12, 16])
    spectra = abs(FOURIER[(k + offsets) % N] @ measured) ** 2
    stored_spectrum = {int(j): i for i, j in enumerate(offsets)}
    raw = spectra[[stored_spectrum[f] for f in disk_f], [RANGE_INDICES[x] for x in disk_r]]
    same = spectra[0, 1:]
    shifted = np.r_[spectra[stored_spectrum[-SHAM_SHIFT], 1:49],
                    spectra[stored_spectrum[SHAM_SHIFT], 49:]]
    ordered = np.partition(np.stack((raw, same, shifted)), RANK - 1, axis=1)[:, RANK - 1]
    if len(raw) != 96 or len(same) != 96 or len(shifted) != 96 or not np.all(np.isfinite(ordered) & (ordered > 0)):
        raise ValueError("The replayed training cell neighborhood is not fully measured")
    ratios = {
        "range_os_at_same_doppler": float(ordered[0] / ordered[1]),
        "range_os_offset_doppler_sham": float(ordered[0] / ordered[2]),
    }
    return ratios, split, error


def describe(values):
    if not values:
        return None
    return dict(zip(("p10", "median", "p90"), np.quantile(values, [.1, .5, .9]).tolist()))


class Finished(Exception):
    """Stop the original main after the verified fixed post-filter comparison."""


def replay(ordinary_source, historic_geometry):
    tools = runpy.run_path(str(HELPERS))
    detect = runpy.run_path(str(PRIOR / "detect.py"))
    m = detect["M"]
    synthetic = synthetic_tone_check()
    checked = {}
    catalogue_changes = []
    measured = {}
    answer = {}
    s = detect["S"].SOURCE
    read = s.read
    raw_background = detect["RSH"].tolist(), detect["DSH"].tolist()

    def with_retry(*args, **kwargs):
        return detect["retry"](read, *args, **kwargs)

    def capture(g, geometry, production, header, rc):
        original = detect["detect_group"](g, geometry, production, header, rc)
        for _, _, start, k, r, _, _ in original[0]:
            key = (g, start, k, r)
            if key not in measured:
                measured[key] = measure_one(rc, start, k, r, *raw_background)
        return original

    def verify_readonly(name, value):
        if name not in {"prelock.json", "blind.json"}:
            raise ValueError("Original evidence cannot be written by this study")
        old_b = (PRIOR / name).read_bytes()
        digest = tools["digest"](old_b)
        new_b = tools["canonical"](value)
        if name == "prelock.json":
            if old_b != new_b:
                raise ValueError("The original practice cutoffs and water cells did not reproduce")
        else:
            if digest != EXPECTED_BLIND:
                raise ValueError("Original blind evidence hash differs")
            old, new = json.loads(old_b), json.loads(new_b)
            prior = old.pop("geometry_receipts")
            fresh = new.pop("geometry_receipts")
            if old != new:
                raise ValueError("The immutable blind outputs or exact waveform evidence changed")
            for a, b in zip(prior, fresh, strict=True):
                altered = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
                if not altered <= {"bytes", "sha256", "http", "content_range"}:
                    raise ValueError("An original geometric data source or selector changed")
                if altered:
                    catalogue_changes.append(dict(url=a["url"], altered_fields=sorted(altered)))
            checked["original_alert_array_sha256"] = old["anonymous_blind_alert_commitment"]
        checked[name] = digest
        return digest

    def compare(old, geo, data, original, eligible):
        if len(original) != 2686 or tools["fingerprint"](original) != checked.get("original_alert_array_sha256"):
            raise ValueError("The complete original 2,686-alert array no longer matches its commitment")
        rules = {"original": original.copy(), "range_os_at_same_doppler": [], "range_os_offset_doppler_sham": [],
                 "phase_same_bin": [], "phase_shifted_8_bins_sham": []}
        values = {k: [] for k in rules if k != "original"}
        paired_range = {"same_only": 0, "shifted_only": 0, "both": 0, "neither": 0}
        paired_phase = paired_range.copy()
        max_error = 0.
        unavailable = 0
        for row in original:
            stats, phase, error = measured[row[1:5]]
            max_error = max(max_error, error)
            if stats is None:
                unavailable += 1
            else:
                votes = []
                for name, background_ratio in stats.items():
                    normalized = row[0] * background_ratio
                    values[name].append(normalized)
                    passed = normalized > 1.
                    if passed:
                        rules[name].append(row)
                    votes.append(passed)
                paired_range[pair_label(votes)] += 1
            votes = []
            for name, q in phase.items():
                values[name].append(q)
                passed = q >= PHASE_CUTOFF
                if passed:
                    rules[name].append(row)
                votes.append(passed)
            paired_phase[pair_label(votes)] += 1
        if max_error > 1e-12:
            raise ValueError("Two half sums failed to reproduce the original Fourier coefficient")
        summary = {name: dict(candidates=len(rows), alerts_per_km2=len(rows) / AREA,
                              by_group=dict(Counter(r[1] for r in rows)),
                              anonymous_array_sha256=tools["fingerprint"](rows),
                              suppressed=len(original) - len(rows),
                              measured_statistic_quantiles=describe(values.get(name))) for name, rows in rules.items()}
        check = dict(original=checked, area_km2=AREA, water_cells=14478, candidate_variants=summary,
                     original_data_catalogue_transport_only=catalogue_changes,
                     synthetic_phase_fixture=synthetic, measured_half_sums_FFT_relative_error_max=max_error,
                     same_candidate_paired_range_counts=paired_range, same_candidate_paired_phase_counts=paired_phase,
                     range_background_candidates_missing_data=unavailable,
                     measured_unique_native_candidates_before_original_geometry_dedup=len(measured),
                     preregistration_sha256=tools["digest"]((HERE / "PROTOCOL.md").read_bytes()),
                     any_reference_positions_read=False)
        with patch.dict(tools["commit"].__globals__, {"HERE": HERE}):
            blind_sha = tools["commit"]("blind_signal.json", check)
        print("Blind candidate outcomes committed; starting public AIS and chart joins.", flush=True)
        historic, extent, _ = m["old_regions"](old)
        track, ais_receipt = detect["retry"](m["acquire"], extent)
        _, keys = m["historic_keys"](track, historic, data["packets"])
        if len(keys) != 4:
            raise ValueError("Expected four independent known tracks")
        with patch.object(sys, "path", sys.path.copy()):
            chart = runpy.run_path(str(CHART / "check_historic_controls.py"))
        chart_ops = runpy.run_path(str(CHART_JOIN))
        receipt = json.loads((CHART / "receipt.json").read_bytes())
        marks, classes, groups, chart_receipt = chart_ops["load_marks"](chart, receipt, detect, old, eligible)
        by_rule = {}
        with patch.dict(m, {"acquire": lambda region: (track, ais_receipt)}):
            for name, rows in rules.items():
                ais = detect["assess"](old, geo, data, rows, eligible)
                by_rule[name] = dict(known_references=ais["current_physically_qualified_known_keys"],
                                      AIS=ais["prespecified_distances"], chart=chart_ops["match"](rows, marks))
        answer.update(blind_signal_sha256=blind_sha, known_existing_AIS_references=len(keys),
                      official_AIS_receipt=ais_receipt, dated_fixed_chart_controls=len(marks),
                      dated_chart_classes=classes, dated_chart_controls_by_group=groups,
                      official_chart_receipt=chart_receipt, reference_matches=by_rule,
                      stored_positions_or_waveforms=False, whole_population_false_alarm_or_precision=None)
        raise Finished

    try:
        overrides = {"detect_group": capture, "dump": verify_readonly, "assess": compare}
        with patch.object(s, "read", with_retry), patch.dict(detect["main"].__globals__, overrides):
            detect["main"](ordinary_source, historic_geometry)
    except Finished:
        pass
    if not answer:
        raise RuntimeError("The post-commit reference measurements were unavailable")
    with patch.dict(tools["commit"].__globals__, {"HERE": HERE}):
        return tools["commit"]("reference_comparison.json", answer)


def pair_label(votes):
    return {(True, True): "both", (True, False): "same_only",
            (False, True): "shifted_only", (False, False): "neither"}[tuple(votes)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_source", type=Path)
    cli.add_argument("ordinary_historic_geometry", type=Path)
    x = cli.parse_args()
    print("Post-commit signal comparison written", replay(x.ordinary_source, x.ordinary_historic_geometry), flush=True)
