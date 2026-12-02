"""Explicit, teacher-free correspondence of fixed nominal slant-range intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from paired import DEVELOPMENT, SOURCE_REDUCTION, read_data

HERE = Path(__file__).resolve().parent
BANDS = 8
SIDE = 8
RIDGE = .1
FAMILIES = ("brightness", "histogram_shape", "within_band_range")


def descriptors(image):
    # Both input axes use author-aligned nominal range columns. Rows may be
    # focused azimuth or measured Doppler, so their identities are pooled out.
    strip = np.asarray(image, dtype="f8").reshape(-1, 64, BANDS, SIDE).transpose(0, 2, 1, 3)
    flat = strip.reshape(len(strip), BANDS, -1)
    p = np.power(10., 2.4 * flat)
    light = np.stack([flat.mean(2), np.log10(p.mean(2))], 2)
    lo, q25, med, q75, hi, peak = np.quantile(flat, [.05, .25, .50, .75, .95, .99], axis=2)
    cap = int(np.ceil(.05*p.shape[-1]))
    mass = np.partition(p, -cap, axis=2)[:, :, -cap:].sum(2) / p.sum(2)
    uneven = np.stack((med-lo, med-q25, q75-med, hi-q75, peak-hi, mass), 2)
    cmean, ctop = strip.mean(axis=2), np.quantile(strip, .9, axis=2)
    structure = np.concatenate((cmean-cmean.mean(2, keepdims=True),
                                ctop-ctop.mean(2, keepdims=True)), axis=2)
    return dict(brightness=light, histogram_shape=uneven, within_band_range=structure)


def chart_residual(z):
    return z - z.mean(axis=1, keepdims=True)


def normalizer(raw, swath):
    centered = chart_residual(raw)
    template = {w: centered[swath == w].mean(axis=0) for w in np.unique(swath)}
    residual = centered - np.stack([template[w] for w in swath])
    scale = residual.std((0, 1))
    scale[scale < 1e-8] = 1.
    return template, scale


def normalized(raw, swath, norm):
    template, scale = norm
    cent = chart_residual(raw)
    return (cent - np.stack([template[w] for w in swath])) / scale


def processed(desc, swath, norms):
    return {k: normalized(desc[k], swath, norms[k]) for k in FAMILIES}


def fit(x, y):
    a, b = x.reshape(-1, x.shape[2]), y.reshape(-1, y.shape[2])
    design = np.vstack((a, np.sqrt(RIDGE*len(a))*np.eye(a.shape[1])))
    targets = np.vstack((b, np.zeros((a.shape[1], b.shape[1]))))
    weights = np.linalg.lstsq(design, targets, rcond=None)[0]
    # Independently solve the penalized normal equations.
    check = np.linalg.solve(a.T @ a + RIDGE*len(a)*np.eye(a.shape[1]), a.T @ b)
    np.testing.assert_allclose(weights, check, atol=1e-10, rtol=0.)
    return weights


def extent(p, y, wrong):
    err = ((p-y)**2).mean(axis=(1, 2))
    wrong_err = ((p-y[wrong])**2).mean(axis=(1, 2))
    refl = ((p-y[:, ::-1])**2).mean(axis=(1, 2))
    baseline = float(np.mean(y*y))
    sim = float(np.mean(p*y) / np.sqrt(np.mean(p*p)*baseline)) if np.any(p) else 0.
    # Recover a known nominal band among the eight bands of the correct chart.
    distance = ((p[:, :, None, :] - y[:, None, :, :])**2).mean(3)
    best = np.min(distance, axis=2)
    ties = np.sum(distance == best[:, :, None], axis=2)
    tr = np.diagonal(distance, axis1=1, axis2=2)
    return dict(charts=len(p), fit_mse=float(err.mean()), wrong_chart_mse=float(wrong_err.mean()),
                reflected_mse=float(refl.mean()), zero_mse=baseline,
                true_closer_than_wrong_chart=int(np.count_nonzero(err < wrong_err)),
                true_closer_than_reflected=int(np.count_nonzero(err < refl)),
                r2_vs_zero=float(1-err.mean()/baseline), residual_direction_cosine=sim,
                within_chart_correct_band_top1=float(np.mean((tr == best)/ties)))


def leave_sar(y, p, sub):
    assert len(y) == len(p)
    residual = float(np.mean((p[sub]-y[sub])**2))
    floor = float(np.mean(y[sub]**2))
    return dict(charts=int(sub.sum()), mse=residual,
                r2_against_corresponding_zero=float(1-residual/floor) if floor else None)


def hidden_values(x, conceal):
    modified = x.copy()
    for a, mask in zip(modified, conceal, strict=True):
        if mask.any():
            a[mask] = np.median(a[~mask])
    return modified


def shuffled_columns(x, day):
    # Preserve histogram and total power independently in every range band.
    rng = np.random.default_rng(7391 + int(day[-4:]))
    c = x.reshape(len(x), 64, BANDS, SIDE)
    perm = np.argsort(rng.uniform(size=(len(x), BANDS, SIDE)), axis=2)
    return np.take_along_axis(c, perm[:, None, :, :], axis=3).reshape(x.shape)


def primary(data):
    train = data["train"]
    x0 = np.flatnonzero(train["wrong_valid"])
    r0 = train["wrong"][x0]
    remap = np.full(len(train["rd"]), -1, dtype=int)
    remap[x0] = np.arange(len(x0))
    r0 = remap[r0]
    assert len(x0) == 293 and np.all(r0 >= 0)
    norms, values = {}, {}
    for view in ("rd", "sar"):
        features = descriptors(train[view][x0])
        swath = train["swath"][x0]
        norms[view] = {k: normalizer(f, swath) for k, f in features.items()}
        values[view] = processed(features, swath, norms[view])
    solved = {}
    xr, ys = values["rd"], values["sar"]
    for family in FAMILIES:
        ff = xr[family] if family == "brightness" else np.concatenate(
            (xr["brightness"], xr[family]), axis=2)
        solved[family] = dict(brightness_only=fit(xr["brightness"], ys[family]),
                              paired_fit=fit(ff, ys[family]),
                              wrong_chart_fit=fit(ff, ys[family][r0]),
                              reflected_band_fit=fit(ff, ys[family][:, ::-1]))
    return norms, solved


def family_input(x, name):
    if name == "brightness":
        return x[name]
    return np.concatenate((x["brightness"], x[name]), axis=2)


def one_day(dev, day, norms, fitters):
    mask = dev["day"] == day
    primary_rows = np.flatnonzero(mask)
    remap = np.full(len(mask), -1, dtype=int)
    remap[primary_rows] = np.arange(len(primary_rows))
    wrong = remap[dev["wrong"][mask]]
    assert (wrong >= 0).all()
    assert (wrong != np.arange(len(wrong))).all()
    swath = dev["swath"][mask]
    geom = dev["geographic_external"][mask]
    occlusion_ok = dev["mask_valid"][mask]
    images = {k: dev[k][mask] for k in ("rd", "sar")}
    clean = {k: processed(descriptors(v), swath, norms[k]) for k, v in images.items()}
    shuffled = processed(descriptors(shuffled_columns(images["rd"], day)), swath, norms["rd"])
    for family in ("brightness", "histogram_shape"):
        np.testing.assert_allclose(clean["rd"][family], shuffled[family], atol=1e-12, rtol=0.)
    masked = {(view, how): processed(descriptors(hidden_values(image, dev[view+"_"+how+"_mask"][mask])),
                                    swath, norms[view])
              for view, image in images.items() for how in ("target", "fake")}
    review = {}
    for family, models in fitters.items():
        inp = family_input(clean["rd"], family)
        twin = clean["sar"][family]
        specs = {}
        for fit_name, model in models.items():
            fore = clean["rd"]["brightness"] if fit_name == "brightness_only" else inp
            specs[fit_name] = extent(fore @ model, twin, wrong)
        selected = models["paired_fit"]
        prediction = inp @ selected
        ablation = dict(clean=leave_sar(twin, prediction, occlusion_ok))
        for how in ("target", "fake"):
            ablation["sar_"+how] = leave_sar(masked["sar", how][family], prediction, occlusion_ok)
            alternate = family_input(masked["rd", how], family) @ selected
            ablation["rd_"+how] = leave_sar(twin, alternate, occlusion_ok)
        review[family] = dict(models=specs,
                              heldout_rd_columns_shuffled=extent(family_input(shuffled, family) @ selected, twin, wrong),
                              one_side_occlusion=ablation,
                              clean_geometry_isolated=leave_sar(twin, prediction, geom))
    return review


def run(data, project):
    groups = read_data(data, project, with_masks=True)
    norms, maps = primary(groups)
    dates = {}
    for day in DEVELOPMENT:
        dates[day] = one_day(groups["development"], day, norms, maps)
        print(day, {
            k: round(v["models"]["paired_fit"]["r2_vs_zero"], 4)
            for k, v in dates[day].items()
        }, flush=True)
    outcome = dict(paired_fit_charts=293, untouched_calibration_charts=79,
                   used_labels_as_input=False, frozen_teacher_used=False,
                   nominal_bands=BANDS, native_columns_per_band=SIDE*SOURCE_REDUCTION,
                   independent_normal_equation_crosscheck=True,
                   within_band_column_shuffle_preserves_orderless_features=True,
                   train_ridge_per_sample=RIDGE, formal_confirmation="unscored", dates=dates)
    (HERE/"matched_axis_results.json").write_text(json.dumps(outcome, indent=2,
                                                           allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    run(args.data, args.project)
