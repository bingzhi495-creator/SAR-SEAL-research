"""Test space-time phase closure on admitted, real eight-pulse West VH windows."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200824", "20200910")
ARMS = ("brightness", "zero", "average")
OUTSIDE = np.r_[0:3, 6:9]


def phase_contrast(wave):
    magnitude = abs(wave)
    unit = np.divide(wave, magnitude, out=np.zeros_like(wave), where=magnitude > 0)
    cell = unit[:-1, :-1] * unit[1:, 1:] * (unit[:-1, 1:] * unit[1:, :-1]).conj()
    count = np.count_nonzero(cell, axis=0)
    inner = [3, 4]
    outer = [0, 1, 6, 7]
    if np.any(count[inner + outer] < 4):
        return np.nan
    coherence = abs(cell.sum(axis=0)) / np.maximum(count, 1)
    return float(coherence[inner].mean() - coherence[outer].mean())


def feature_sets(wave):
    if wave.shape != (8, 9) or not np.iscomplexobj(wave) or not np.isfinite(wave).all():
        raise ValueError("A finite measured eight-pulse, nine-track complex window is required")
    original = wave.astype(np.complex128)
    shifted = original.copy()
    shifted[:, 1::2] = np.roll(shifted[:, 1::2], 3, axis=0)
    real, control = phase_contrast(original), phase_contrast(shifted)
    if not np.isfinite([real, control]).all():
        return None
    power = abs(np.fft.fft(original, axis=0, norm="ortho"))**2
    eps = max(float(power.max())*1e-12, 1e-300)
    core = power[:, 3:6]
    contrast = np.log((np.quantile(core, .95)+eps)/(np.median(power[:, OUTSIDE])+eps))
    fraction = core.sum() / max(power.sum(), eps)
    return {a: np.array([contrast, fraction, value])
            for a, value in zip(ARMS, (0., real, control), strict=True)}


def training(project, data):
    short = runpy.run_path(str(PUBLIC/"west_mixed_short_spectral/model.py"))
    iso = runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/model.py"))
    api = runpy.run_path(str(PUBLIC/"rd_disjoint_spectral_rank/study.py"))
    raw, census = short["training"](project, data, iso)
    rows = {key: [(p, s, role, signal[:, 12:21]) for p, s, role, signal in objects
                  if feature_sets(signal[60:68, 12:21]) is not None] for key, objects in raw.items()}
    fit = short["fit_width"]
    with patch.dict(fit.__globals__, {"feature_sets": feature_sets}):
        models, results = fit(rows, 8, api, iso)
    return models, dict(fit=results, training_by_acquisition=iso["product_receipt"](rows),
                        initial_cohort=census, common_objects=iso["populations"](
                            [row for objects in rows.values() for row in objects]),
                        two_evaluation_acquisitions_excluded=True, formal_confirmation_scored=False)


def processor(oracle, parent):
    def process(project, native, api, frame, raw, chart, swath):
        inverse, _, sensor = api[6:9]
        header = native["source_header"](project, chart, frame["product"], str(swath))
        annotations = project/"engineering_local"/"safe_annotations"
        native["ordinary"](annotations/frame["product"]/f"IW{swath}.xml")
        geo = sensor(header, annotations, len(raw))[0]
        corners = np.column_stack(frame["forward"](geo.longitudes, geo.latitudes))
        center = corners.mean(axis=0)
        ids = np.asarray(frame["tree"].query_ball_point(
            center, np.linalg.norm(corners-center, axis=1).max()+100), dtype=int)
        if not len(ids):
            return False
        row, col = inverse(geo, frame["lat"][ids], frame["lon"][ids])
        inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
        ids, row, col = ids[inside], row[inside], col[inside]
        pulse, track = np.floor(np.column_stack((geo.pulse(row), col))+.5).astype(int).T
        useful = False
        for priority, shift in enumerate((0, 1, -1)):
            entries = oracle["measured"](raw, geo, parent, row, col, pulse, track, (8, 9, shift, False))
            margin = np.minimum.reduce((row, 511-row, col, 511-col, pulse+shift-4,
                                       len(raw)-pulse-shift-4, track-4, raw.shape[1]-track-5))
            for j in entries:
                i = ids[j]
                key = (priority, -float(margin[j]), chart)
                old = frame["window_order"][i]
                if old is None or key < old:
                    frame["window_order"][i] = key
                    frame["waveform"][i] = raw[pulse[j]+shift-4:pulse[j]+shift+4, track[j]-4:track[j]+5]
                    useful = True
        return useful
    return process


def main(project, data, out):
    relative = runpy.run_path(str(PUBLIC/"west_mixed_relative_doppler/study.py"))
    prior = runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/study.py"))
    oracle = runpy.run_path(str(PUBLIC/"west_mixed_nested_window_oracle/study.py"))
    parent = runpy.run_path(str(PUBLIC/"west_short_vh_parent_support/study.py"))["parent_sample"]
    model, fit = training(project, data)
    fit["protocol_sha256"] = sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    prior["save"](out/"fit.json", fit)
    history, scene, native, api = relative["prepare"](project, data)
    for day in DAYS:
        frame = scene[day]
        size = len(frame["role"])
        frame["window_order"] = [None] * size
        frame["waveform"] = np.full((size, 8, 9), np.nan+1j*np.nan, dtype=np.complex64)
    with patch.dict(relative["stream"].__globals__, {"process_chip": processor(oracle, parent)}):
        receipt = relative["stream"](project, data, scene, native, api)
    checked = prior["read"](PUBLIC/"west_mixed_nested_window_oracle/results.json")["observed_by_day"]
    input_counts = {}
    for day in DAYS:
        frame = scene[day]
        role, near = frame["role"], frame["facility"]
        observed = np.array([v is not None for v in frame["window_order"]])
        features = [feature_sets(wave) if fits else None
                    for wave, fits in zip(frame["waveform"], observed, strict=True)]
        supported = np.array([f is not None for f in features])
        frame["width"] = np.where(supported, 128, 0)
        frame["spectral_features"] = {arm: np.array([
            value[arm] if value is not None else np.full(3, np.nan) for value in features]) for arm in ARMS}
        groups = {"all": np.ones(len(role), dtype=bool), "facility_inside_50m": near,
                  "facility_outside_50m": ~near}
        input_counts[day] = {}
        for name, mask in groups.items():
            count = prior["count"](role, mask & observed)
            assert count == checked[day][name]["parent_8x9_pm1_union"]
            input_counts[day][name] = dict(window=count, feature=prior["count"](role, mask & supported))
        print(day, input_counts[day]["all"], flush=True)
    output = prior["readout"](scene, history, {"evaluated_products": {scene[d]["product"] for d in DAYS},
                                              "models": {"eight_pulse": model}}, relative)
    for day in output["by_day"].values():
        day["support_8x9_by_role"] = day.pop("support_128x33_by_role")
        for scope in day["scopes"].values():
            scope["support_8x9"] = scope.pop("support_128x33")
    output["actual_pulses"] = 8
    output["actual_range_bins"] = 9
    output["by_scope"] = input_counts
    output["public_waveform_read"] = receipt
    output["fit_sha256"] = sha256((out/"fit.json").read_bytes()).hexdigest()
    del output["no_short_aperture_substitution"]
    prior["save"](out/"results.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("project", "data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.project.resolve(), args.data.resolve(), args.output.resolve())
