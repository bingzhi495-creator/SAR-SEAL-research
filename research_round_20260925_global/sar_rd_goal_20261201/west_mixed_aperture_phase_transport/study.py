"""Fit and replay physical aperture controls on identical ordinary observations."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200824", "20200910")
LENGTHS = (64, 32, 16, 8)
ARMS = ("power", "closure", "rolled")
QUOTAS = (.05, .10, .20)
OUTSIDE = np.r_[0:3, 6:9]


def central(wave, width):
    start = (len(wave)-width)//2
    return wave[start:start+width]


def closure_contrast(wave):
    m = abs(wave)
    unit = np.divide(wave, m, out=np.zeros_like(wave), where=m > 0)
    cell = unit[:-1, :-1] * unit[1:, 1:] * (unit[:-1, 1:] * unit[1:, :-1]).conj()
    count = np.count_nonzero(cell, axis=0)
    inner, outer = [3, 4], [0, 1, 6, 7]
    if np.any(count[inner+outer] < len(wave)//2):
        return np.nan
    coherence = abs(cell.sum(axis=0))/np.maximum(count, 1)
    return float(coherence[inner].mean()-coherence[outer].mean())


def feature_sets(wave):
    if wave.shape not in {(n, 9) for n in LENGTHS} or not np.isfinite(wave).all() or not np.iscomplexobj(wave):
        raise ValueError("Expected an actual finite nine-track complex aperture")
    original = wave.astype(np.complex128)
    moved = original.copy()
    moved[:, 1::2] = np.roll(moved[:, 1::2], 3*len(wave)//8, axis=0)
    actual, control = closure_contrast(original), closure_contrast(moved)
    if not np.isfinite([actual, control]).all():
        return None
    power = abs(np.fft.fft(original, axis=0, norm="ortho"))**2
    eps = max(float(power.max())*1e-12, 1e-300)
    center = power[:, 3:6]
    contrast = np.log((np.quantile(center, .95)+eps)/(np.median(power[:, OUTSIDE])+eps))
    fraction = center.sum()/max(power.sum(), eps)
    return {arm: np.array([contrast, fraction, value])
            for arm, value in zip(ARMS, (0., actual, control), strict=True)}


def fit_models(project, data, read):
    prior = runpy.run_path(str(PUBLIC/"west_mixed_short_spectral/model.py"))
    iso = runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/model.py"))
    api = runpy.run_path(str(PUBLIC/"rd_disjoint_spectral_rank/study.py"))
    raw, census = prior["training"](project, data, iso)
    cohorts = {n: {} for n in LENGTHS}
    for product, objects in raw.items():
        for name, swath, label, wave in objects:
            features = [feature_sets(central(wave[:, 12:21], n)) for n in LENGTHS]
            if any(v is None for v in features):
                continue
            for n, x in zip(LENGTHS, features, strict=True):
                cohorts[n].setdefault(product, []).append((name, swath, label, x))
    if any(len(groups) != 8 for groups in cohorts.values()):
        raise ValueError("Missing one or more physically measured early products")
    old = read(PUBLIC/"west_mixed_8x9_phase_closure/fit.json")
    previous = {"power": "brightness", "closure": "zero", "rolled": "average"}
    fitted, ledger = {}, {}
    for n, cohort in cohorts.items():
        all_rows = [r for rows in cohort.values() for r in rows]
        fitted[n], ledger[str(n)] = {}, {}
        for arm in ARMS:
            scores, labels = [], []
            for held, validation in cohort.items():
                train = [r for product, rows in cohort.items() if product != held for r in rows]
                _, model = api["fit"](train, arm)
                scores.extend(api["score"](validation, arm, model))
                labels.extend(x[2] for x in validation)
            scores, labels = np.asarray(scores), np.asarray(labels)
            cut = api["recall80"](labels, scores)
            weights, model = api["fit"](all_rows, arm)
            ship_scores = np.sort(scores[labels == 1])
            digest = sha256(weights.astype("<f8").tobytes()).hexdigest()
            fitted[n][arm] = (model, cut, ship_scores)
            ledger[str(n)][arm] = dict(cut=cut, fit_sha256=digest, fold_ship=int(((scores>=cut)&(labels==1)).sum()),
                                       fold_nonship=int(((scores>=cut)&(labels==0)).sum()))
            if n == 8 and len(all_rows) == 288:
                reference = old["fit"][previous[arm]]
                assert digest == reference["fit_sha256"] and cut == reference["threshold"]
    return fitted, dict(by_aperture=ledger, common_population=iso["populations"](
        [r for rows in cohorts[8].values() for r in rows]), training_catalogue=census,
        early_training_acquisitions=8, prior_eight_fit_exact=len([r for rows in cohorts[8].values() for r in rows])==288,
        formal_confirmation_scored=False,
        protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest())


def measure_chip(oracle, parent):
    def process(project, native, api, frame, raw, chart, swath):
        inverse, _, sensor = api[6:9]
        header = native["source_header"](project, chart, frame["product"], str(swath))
        annotations = project/"engineering_local"/"safe_annotations"
        native["ordinary"](annotations/frame["product"]/f"IW{swath}.xml")
        geo = sensor(header, annotations, len(raw))[0]
        corners = np.column_stack(frame["forward"](geo.longitudes, geo.latitudes))
        midpoint = corners.mean(axis=0)
        idx = np.asarray(frame["tree"].query_ball_point(
            midpoint, np.linalg.norm(corners-midpoint, axis=1).max()+100), dtype=int)
        if not len(idx):
            return False
        row, col = inverse(geo, frame["lat"][idx], frame["lon"][idx])
        good = (row>=0)&(row<=511)&(col>=0)&(col<=511)
        idx, row, col = idx[good], row[good], col[good]
        t, x = np.floor(np.column_stack((geo.pulse(row), col))+.5).astype(int).T
        changed = False
        for n in LENGTHS:
            for choice, shift in enumerate((0, 1, -1) if n==8 else (0,)):
                supported = oracle["measured"](raw, geo, parent, row, col, t, x, (n, 9, shift, False))
                margin = np.minimum.reduce((row, 511-row, col, 511-col, t+shift-n//2,
                                           len(raw)-t-shift-n//2, x-4, raw.shape[1]-x-5))
                for j in supported:
                    k = idx[j]
                    key = (choice, -float(margin[j]), chart)
                    saved = frame["windows"][n][k]
                    if saved is None or key < saved[0]:
                        center = t[j]+shift
                        wave = raw[center-n//2:center+n//2, x[j]-4:x[j]+5].copy()
                        frame["windows"][n][k] = key, wave
                        changed = True
        return changed
    return process


def prepare_features(frame, facts, role_count):
    measured = {}
    for n in LENGTHS:
        measured[n] = np.array([one is not None for one in frame["windows"][n]])
    for n, previous in ((32,"parent_32x9"), (16,"parent_16x9"), (8,"parent_8x9_pm1_union")):
        assert role_count(frame["role"], measured[n]) == facts["all"][previous]
    routes = {name: {} for name in ("same64", "same32", "same16", "longest")}
    for i in range(len(frame["role"])):
        for source in LENGTHS:
            entry = frame["windows"][source][i]
            if entry is None:
                continue
            x = {n: feature_sets(central(entry[1], n)) for n in LENGTHS if n<=source}
            if any(value is None for value in x.values()):
                continue
            if source>8:
                routes[f"same{source}"][i] = source, x
            if i not in routes["longest"]:
                routes["longest"][i] = source, x
    return measured, routes


def scores(rows, width, arm, fitted, size):
    cut_order = np.full(size, np.nan)
    margin = np.full(size, np.nan)
    widths = np.zeros(size, dtype=int)
    for i, (source, features) in rows.items():
        n = source if width == "adaptive" else width
        prediction, cut, early_ships = fitted[n][arm]
        score = float(prediction(features[n][arm][None, :])[0])
        # Higher is more ship-like. Early held ship percentiles compare different apertures.
        cut_order[i] = np.searchsorted(early_ships, score, side="right")/len(early_ships)
        margin[i] = score-cut
        widths[i] = n
    return cut_order, margin, widths


def readout(scene, clouds, history, fitted, context, prior, rel):
    rank, cut, references, area = scene["scoring"]
    compare = rel["compare"] if "compare" in rel else runpy.run_path(
        str(PUBLIC/"west_residual_coherence/study.py"))["compare"]
    pairs = {"same64": LENGTHS, "same32": (32,16,8), "same16": (16,8), "longest": ("adaptive",8)}
    summary = {}
    for domain, widths in pairs.items():
        domain_output = {}
        for width in widths:
            by_arm = {}
            for arm in ARMS:
                per_day, marks = {}, {key: {} for key in ("fixed", *(str(v) for v in QUOTAS))}
                removed = {key: {} for key in marks}
                for day in DAYS:
                    f = scene[day]
                    orders, margins, lengths = scores(clouds[day][domain], width, arm, fitted, len(f["role"]))
                    active = np.flatnonzero(lengths)
                    primary_rank = orders if width == "adaptive" else margins
                    ordered = active[np.lexsort((active, margins[active], primary_rank[active]))]
                    selection = {"fixed": margins<0}
                    for q in QUOTAS:
                        flag = np.zeros(len(lengths), dtype=bool)
                        flag[ordered[:int(q*len(ordered))]] = True
                        selection[str(q)] = flag
                    for rule, used in selection.items():
                        marks[rule][day] = f["graph"].mark(f["calls"][~used])
                        removed[rule][day] = prior["count"](f["role"], used)
                    label = f["role"] == "tp"
                    known = (lengths>0)&(label | (f["role"]=="explicit_nonship"))
                    per_day[day] = dict(by_input_pulses={str(n):prior["count"](f["role"], lengths==n) for n in LENGTHS},
                                        measured=prior["count"](f["role"], lengths>0),
                                        known_auc=rel["pair_auc"](primary_rank[known], label[known]))
                points = {}
                for rule, predictions in marks.items():
                    point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(predictions), cut, references, area)
                    points[rule] = dict(point=point, removed=removed[rule], identities={
                        d: compare(scene[d]["marks"], pred) for d,pred in predictions.items()})
                by_arm[arm] = dict(by_day=per_day, points=points)
            domain_output[str(width)] = by_arm
        summary[domain] = domain_output
    return dict(source_baseline=history["baseline"], physical_support=context, domains=summary,
                formal_confirmation_scored=False, historical_only=True)


def main(project, data, output):
    rel = runpy.run_path(str(PUBLIC/"west_mixed_relative_doppler/study.py"))
    prior = runpy.run_path(str(PUBLIC/"west_mixed_spectral_frozen/study.py"))
    previous = runpy.run_path(str(PUBLIC/"west_mixed_nested_window_oracle/study.py"))
    parent = runpy.run_path(str(PUBLIC/"west_short_vh_parent_support/study.py"))["parent_sample"]
    models, fit = fit_models(project, data, prior["read"])
    prior["save"](output/"fit.json", fit)
    history, scene, native, api = rel["prepare"](project, data)
    for day in DAYS:
        scene[day]["windows"] = {n:[None]*len(scene[day]["role"]) for n in LENGTHS}
    with patch.dict(rel["stream"].__globals__, {"process_chip": measure_chip(previous, parent)}):
        receipt = rel["stream"](project, data, scene, native, api)
    support = prior["read"](PUBLIC/"west_mixed_nested_window_oracle/results.json")["observed_by_day"]
    cloud, context = {}, {}
    for day in DAYS:
        frame = scene[day]
        measured, cloud[day] = prepare_features(frame, support[day], prior["count"])
        context[day] = {str(n): prior["count"](frame["role"], mask) for n,mask in measured.items()}
        print(day, "measured sizes", {k: sum(c.values()) for k,c in context[day].items()}, flush=True)
    result = readout(scene, cloud, history, models, context, prior, rel)
    result["waveform_read"] = receipt
    result["fit_sha256"] = sha256((output/"fit.json").read_bytes()).hexdigest()
    prior["save"](output/"results.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("project", "data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.project.resolve(), args.data.resolve(), args.output.resolve())
