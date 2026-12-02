"""Measure whether a focused SAR teacher improves known-strip RD ship ranking."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_modern_mapping"))
from paired import DEVELOPMENT, TRAIN, read_data

WIDTH = 8
STRENGTH_FEATURES = 2
PENALTY = 0.05
SOFT_SHARE = 0.5
N_STEPS = 100


def ranges(mask):
    columns = np.flatnonzero(mask.any(axis=0))
    start = int(np.clip((columns[0] + columns[-1] + 1 - WIDTH) // 2, 0, mask.shape[1] - WIDTH))
    far = max((0, mask.shape[1] - WIDTH), key=lambda x: abs(x - start))
    assert abs(far - start) >= WIDTH
    return (slice(start, start + WIDTH), slice(far, far + WIDTH))


def features(strip):
    """Pool the nonshared axis and use only strength, spread, and range structure."""
    values = strip.astype("f8")
    power = np.power(10.0, 2.4 * values)
    center = values.mean()
    log_power = np.log10(power.mean())
    q50, q90, q99 = np.quantile(values, [.5, .9, .99])
    top = int(np.ceil(values.size * .05))
    peak_fraction = np.partition(power.ravel(), -top)[-top:].sum() / power.sum()
    column_mean = values.mean(axis=0)
    column_upper = np.quantile(values, .9, axis=0)
    normalized_range_power = power.sum(axis=0) / power.sum()
    return np.array([center, log_power, q90-q50, q99-q90, peak_fraction,
                     column_upper.max()-np.median(column_upper),
                     np.mean(np.abs(np.diff(column_mean))),
                     np.square(normalized_range_power).sum()])


def views(group, domain):
    image = group[domain]
    mask = group[domain + "_target_mask"]
    output = np.zeros((len(image), 2, 8))
    for pos in np.flatnonzero(group["mask_valid"]):
        arr = image[pos]
        strips = ranges(mask[pos])
        for side, span in enumerate(strips):
            output[pos, side] = features(arr[:, span])
            # Aggregates ignore the ordering of Doppler/SAR azimuth while keeping range.
            np.testing.assert_allclose(output[pos, side], features(arr[::-1, span]), rtol=0, atol=1e-12)
    return output


def eligible_cycle(group):
    wrong = group["wrong"]
    legal = group["mask_valid"] & group["wrong_valid"]
    while True:
        new = legal & legal[wrong]
        if np.array_equal(new, legal):
            break
        legal = new
    pick = np.flatnonzero(legal)
    restore = np.full(len(wrong), -1)
    restore[pick] = np.arange(len(pick))
    perm = restore[wrong[pick]]
    assert np.array_equal(np.sort(perm), np.arange(len(pick)))
    assert np.all(perm != np.arange(len(perm)))
    return pick, perm


def labels(ship):
    result = np.zeros((len(ship), 2), dtype="f8")
    result[:, 0] = ship
    return result


def fit(x, targets, hard, count):
    """Full-batch balanced logistic objective with deterministic zero initialization."""
    mat = x[..., :count].reshape(-1, count)
    target = targets.ravel()
    reference = hard.ravel() == 1
    weight = np.where(reference, .5/reference.sum(), .5/(~reference).sum())
    mean = mat.mean(axis=0)
    scale = np.maximum(mat.std(axis=0), 1e-6)
    scaled = (mat - mean) / scale

    def objective(w):
        a, bias = w[:-1], w[-1]
        logits = scaled @ a + bias
        residual = weight * (expit(logits) - target)
        loss = np.dot(weight, np.logaddexp(0, logits) - target * logits) + .5 * PENALTY * np.dot(a, a)
        gradient = np.r_[scaled.T @ residual + PENALTY * a, residual.sum()]
        return loss, gradient

    res = minimize(objective, np.zeros(count+1), jac=True, method="L-BFGS-B",
                   options={"maxiter": N_STEPS, "ftol": 1e-13, "gtol": 1e-9})
    error = float(np.abs(objective(res.x)[1]).max())
    assert res.success and error < 1e-6
    coef, bias = res.x[:-1], res.x[-1]
    def predict(v):
        return ((v[..., :count] - mean) / scale) @ coef + bias

    return predict, dict(parameters=count+1, iterations=int(res.nit), maximum_gradient=error)


def teach(early_sar, hard, day):
    """Cross-fit separately by early capture date to reduce teacher memorization."""
    scores, strength = np.full(hard.shape, np.nan), np.full(hard.shape, np.nan)
    receipts = {}
    for visit in TRAIN:
        pick = day == visit
        model, complete = fit(early_sar[~pick], hard[~pick], hard[~pick], 8)
        light, control = fit(early_sar[~pick], hard[~pick], hard[~pick], STRENGTH_FEATURES)
        scores[pick] = model(early_sar[pick])
        strength[pick] = light(early_sar[pick])
        receipts[visit] = dict(heldout_charts=int(pick.sum()), complete=complete, brightness=control)
    assert np.isfinite(scores).all() and np.isfinite(strength).all()
    return scores, strength, receipts


def compare(left, right):
    margins = left - right
    return dict(n=int(margins.size), wins=int((margins > 1e-10).sum()), ties=int((abs(margins) <= 1e-10).sum()),
                mean_margin=float(np.mean(margins)) if len(margins) else None)


def hard_pairs(group, x, must_scan, train_brightness_scale):
    """Fixed closest nonship in corrected brightness within a given date and swath."""
    ship = np.flatnonzero(group["mask_valid"] & (group["y"] == 1) & must_scan)
    pos, neg = [], []
    for i in ship:
        controls = np.flatnonzero(group["mask_valid"] & (group["y"] == 0) &
                                  (group["day"] == group["day"][i]) &
                                  (group["swath"] == group["swath"][i]) & must_scan)
        if len(controls):
            strengths = x[controls, 0, :STRENGTH_FEATURES] - x[i, 0, :STRENGTH_FEATURES]
            other = int(controls[np.argmin(np.sum((strengths / train_brightness_scale)**2, axis=1))])
            pos.append(i)
            neg.append(other)
    return np.asarray(pos, dtype=int), np.asarray(neg, dtype=int)


def decode(scores, x, group, sel, scale):
    valid = group["mask_valid"] & sel
    ship = valid & (group["y"] == 1)
    nonship = valid & (group["y"] == 0)
    wrong = group["wrong"]
    far_decoy = ship & group["wrong_valid"] & group["mask_valid"][wrong] & sel[wrong]
    hard_pos, hard_neg = hard_pairs(group, x, sel, scale)
    return dict(ship_target_vs_equal_area_far=compare(scores[ship, 0], scores[ship, 1]),
                nonship_target_vs_own_far=compare(scores[nonship, 0], scores[nonship, 1]),
                ship_target_vs_same_day_same_class_wrong_far=compare(scores[far_decoy, 0],
                                                                      scores[wrong[far_decoy], 1]),
                ship_target_vs_brightness_matched_nonship_target=compare(scores[hard_pos, 0], scores[hard_neg, 0]),
                brightness_matched_nonship_unique=int(len(np.unique(hard_neg))),
                nominal_target_binary_at_0p5=dict(n_ships=int(ship.sum()),
                                                   n_nonships=int(nonship.sum()),
                                                   ship_scores_at_or_above_zero=int((scores[ship, 0]>=0).sum()),
                                                   nonship_scores_at_or_above_zero=int((scores[nonship, 0]>=0).sum())))


def run(data, project):
    split = read_data(data, project, with_masks=True)
    early, dev = split["train"], split["development"]
    fit_ids, perm = eligible_cycle(early)
    sar_x = views(early, "sar")[fit_ids]
    train_x = views(early, "rd")[fit_ids]
    dev_x = views(dev, "rd")
    hard = labels(early["y"][fit_ids])
    teacher, light, teacher_fit = teach(sar_x, hard, early["day"][fit_ids])
    delta = teacher - light
    targets = {
        "brightness_supervised": hard,
        "structure_supervised": hard,
        "true_teacher": (1-SOFT_SHARE)*hard + SOFT_SHARE*expit(teacher),
        "shuffled_teacher": (1-SOFT_SHARE)*hard + SOFT_SHARE*expit(teacher[perm]),
        "true_brightness_teacher": (1-SOFT_SHARE)*hard + SOFT_SHARE*expit(light),
        "shuffled_brightness_teacher": (1-SOFT_SHARE)*hard + SOFT_SHARE*expit(light[perm]),
        "true_brightness_residual_teacher": (1-SOFT_SHARE)*hard + SOFT_SHARE*expit(delta),
        "shuffled_brightness_residual_teacher": (1-SOFT_SHARE)*hard + SOFT_SHARE*expit(delta[perm]),
    }
    source_oof = {}
    for name, logits in (("structure", teacher), ("brightness", light), ("logit_difference", delta)):
        role = early["y"][fit_ids] == 1
        source_oof[name] = dict(ship_target_vs_own_far=compare(logits[role, 0], logits[role, 1]),
                                nonship_target_vs_own_far=compare(logits[~role, 0], logits[~role, 1]))

    scale = np.maximum(train_x[..., :STRENGTH_FEATURES].reshape(-1, STRENGTH_FEATURES).std(axis=0), 1e-6)
    subset = {"all": np.ones(len(dev_x), dtype=bool), "geographic_centers": dev["geographic_external"]}
    subset.update({k: dev["day"] == k for k in DEVELOPMENT})
    results = {k: {} for k in subset}
    fitted = {}
    for name, lab in targets.items():
        width = STRENGTH_FEATURES if name == "brightness_supervised" else 8
        model, receipt = fit(train_x, lab, hard, width)
        fitted[name] = receipt
        score = model(dev_x)
        for tag, pick in subset.items():
            results[tag][name] = decode(score, dev_x, dev, pick, scale)
    print("true train n:", len(fit_ids), "dev:", len(dev_x), flush=True)
    for tag, group in results.items():
        brief = {
            name: [report["ship_target_vs_equal_area_far"]["wins"],
                   report["ship_target_vs_equal_area_far"]["n"],
                   report["ship_target_vs_same_day_same_class_wrong_far"]["wins"],
                   report["ship_target_vs_brightness_matched_nonship_target"]["wins"],
                   report["ship_target_vs_brightness_matched_nonship_target"]["n"]]
            for name, report in group.items()
        }
        print(tag, json.dumps(brief), flush=True)
    summaries = dict(strip_columns=WIDTH, strip_rows=64, train_charts=len(fit_ids),
                     train_ship_charts=int(early["y"][fit_ids].sum()), unused_calibration_charts=len(split["calibration"]["rd"]),
                     development_charts=len(dev_x), development_charts_with_nominal_box=int(dev["mask_valid"].sum()),
                     early_paired_train_same_date_swath_class_and_geography=True,
                     teachers_use_early_focused_sar_only_with_cross_fitting=True, train_ridge=PENALTY,
                     max_optimizer_steps=N_STEPS, student_soft_teacher_weight=SOFT_SHARE,
                     solver="L-BFGS-B with zero initialization and analytic gradient", formal_confirmation="unscored",
                     teacher_fit=teacher_fit, source_oof=source_oof, student_fit=fitted, results=results)
    (HERE/"summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    args = cli.parse_args()
    run(args.data, args.project)


