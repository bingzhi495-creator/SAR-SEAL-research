"""Fit and assess the pre-registered frozen full-ResNet linear probes."""
import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_rd_focus_transfer"))
from focus_inputs import DAYS, TEST, put
from transfer import partitions, threshold, metrics
from verify_transfer import group_auc

ARMS = ("moco", "random_23", "random_47", "random_89")
ROUTES = {"focus_to_focus": ("focused", "focused"), "focus_to_rd": ("focused", "rd"),
          "rd_to_rd": ("rd", "rd")}


def fit_probe(views, domain, y, train):
    x = views[domain][train].astype("f8")
    mean = x.mean(0)
    raw_sd = x.std(0)
    scale = np.maximum(raw_sd, .001)
    standardized = {k: np.clip((v - mean) / scale, -8, 8) for k, v in views.items()}
    x = standardized[domain][train]
    y_fit = y[train]
    clf = LogisticRegression(C=.01, max_iter=500, solver="lbfgs", class_weight="balanced", tol=1.e-5)
    clf.fit(x, y_fit)
    scores = {k: clf.predict_proba(v)[:, 1] for k, v in standardized.items()}
    weights = len(y_fit) / (2 * np.bincount(y_fit)[y_fit])
    residual = weights * (scores[domain][train] - y_fit)
    weight_grad = x.T @ residual + clf.coef_.ravel() / clf.C
    gradient = float(np.max(np.abs(np.r_[weight_grad, residual.sum()])) / len(y_fit))
    assert gradient < .002 and int(clf.n_iter_[0]) < 500
    return scores, dict(iterations=int(clf.n_iter_[0]), max_abs_weighted_gradient_per_example=gradient,
                        std_floored_dimensions=int((raw_sd < .001).sum()),
                        train_ship=int(y_fit.sum()), train_nonship=int((1-y_fit).sum()),
                        dimensions=x.shape[1], fitted_parameters=clf.coef_.size + clf.intercept_.size)


def main(data):
    cache = data / HERE.name
    base = data / "native_rd_crop_classification" / "derived"
    with np.load(data / "native_rd_focus_transfer" / "paired.npz") as paired, np.load(base / "cohort.npz") as original:
        assert all(np.array_equal(paired[k], original[k]) for k in ("key", "day", "y", "lat", "lon"))
        assert np.array_equal(paired["rd"], original["x"])
        y, day, swath = paired["y"], paired["day"], original["swath"]
        train, cal, late, far = partitions(paired)
    assert np.array_equal(far, np.load(base / "far.npy"))
    assert [int(m.sum()) for m in (train, cal, late, far)] == [298,79,154,83]
    scores, heads = {}, {}
    for arm in ARMS:
        with np.load(cache / (arm + ".npz")) as src:
            views = {k: src[k].astype("f8") for k in ("focused", "rd")}
        assert all(v.shape == (531, 2048) and np.isfinite(v).all() for v in views.values())
        for domain in views:
            pred, heads[arm + "_" + domain] = fit_probe(views, domain, y, train)
            for route, (trained, tested) in ROUTES.items():
                if domain == trained:
                    scores[arm + "_" + route] = pred[tested]
    for route in ROUTES:
        scores["random_mean_" + route] = np.mean([scores[a + "_" + route] for a in ARMS[1:]], axis=0)
    np.savez_compressed(cache / "scores.npz", **scores)
    scopes = dict(train=train, calibration=cal, later=late, later_far=far,
                  **{d: day == d for d in DAYS}, **{d+"_far": (day==d)&far for d in TEST})
    report, cuts = {}, {}
    for arm in (*ARMS, "random_mean"):
        for route in ROUTES:
            name = arm + "_" + route
            own = scores[name]
            head_cal = scores[arm + "_focus_to_focus"] if route == "focus_to_rd" else own
            cut = threshold(y[cal], head_cal[cal])
            view_cut = threshold(y[cal], own[cal])
            cuts[name] = dict(training_view_july=cut, testing_view_july=view_cut)
            groups = {}
            for k, mask in scopes.items():
                groups[k] = dict(training_view_cut=metrics(y[mask], own[mask], cut),
                                 testing_view_cut=metrics(y[mask], own[mask], view_cut))
                if (mask & late).any() and not (mask & ~late).any():
                    groups[k]["within_date_swath"] = group_auc(y, own, day, swath, mask)
            assert groups["later"]["within_date_swath"]["comparable_ship_nonship_pairs"] == 672
            assert groups["later_far"]["within_date_swath"]["comparable_ship_nonship_pairs"] == 161
            report[name] = groups
    put(HERE / "thresholds.json", cuts)
    put(HERE / "heads.json", heads)
    put(HERE / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)

