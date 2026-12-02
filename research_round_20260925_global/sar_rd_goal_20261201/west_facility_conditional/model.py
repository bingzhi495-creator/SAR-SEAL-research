"""Score candidate proximity and same-sample RD response relative to a mapped facility."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from relative import features

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_paired_identity_distill"))
from student import EARLY, audit, labelled, read_rd

NEAR = 120.
HARD = 50.
WIDTHS = (0., .5, 1., 2., 4.)
HEADS = ("distance_identity", "toward_identity", "rotated_identity")
DISTANCE_ARMS = ("distance", "stable_distance", "distance_on_controls", "shifted_control")


@dataclass
class Bank:
    calls: np.ndarray
    distance: np.ndarray
    stable: np.ndarray
    group: np.ndarray
    comparable: np.ndarray
    shifted: np.ndarray
    direction: dict


def distance_weight(distance):
    assert np.all(distance >= 0.)
    return np.maximum(0., 1. - distance / NEAR)


def position_controls(own, shifted, comparable):
    count = comparable.sum(axis=1)
    true = np.where(count > 0, distance_weight(own), 0.)
    false = (distance_weight(shifted) * comparable).sum(axis=1) / np.maximum(1, count)
    return true, false


def apply(calls, penalty, width):
    assert np.all((0 <= penalty) & (penalty <= 1)) and width >= 0
    result = calls.copy()
    result[:, 0] -= penalty * width
    assert np.all(result[:, 0] <= calls[:, 0])
    np.testing.assert_array_equal(result[penalty == 0], calls[penalty == 0])
    return result


def read_bank(data, day, scope):
    rd_file = audit.ordinary(data / "rd_masked_patch_rank" / f"{day}_patches.npz")
    with np.load(rd_file, allow_pickle=False) as rd:
        calls, patches, mask = [rd[f"{scope}_{k}"] for k in ("calls", "patches", "mask")]
    file = audit.ordinary(data / HERE.name / f"{day}_catalog.npz")
    with np.load(file, allow_pickle=False) as a:
        np.testing.assert_array_equal(a[f"{scope}_calls"], calls)
        distance, stable, group, offset, comparable, shifted = (a[f"{scope}_{k}"] for k in
            ("distance_m", "stable_distance_m", "station_group", "offset_en", "control_valid", "control_distance_m"))
    n = len(calls)
    assert distance.shape == stable.shape == group.shape == (n,)
    assert comparable.shape == shifted.shape == (n, 4) and comparable.dtype == bool
    assert np.all(stable >= distance - 1e-7) and np.all((group < 0) == ~np.isfinite(distance))
    direction = features(patches, mask, offset)
    assert direction["supported"].shape == (n,)
    return Bank(calls, distance, stable, group, comparable, shifted, direction)


def measured(bank, rows, arm):
    observed = bank.direction["supported"][rows]
    real = bank.direction["toward"]
    rotation = bank.direction["orthogonal"]
    physical = real[rows] if arm == "toward_identity" else rotation[rows] if arm == "rotated_identity" else np.zeros_like(real[rows])
    proximity_for_fit = np.clip(1. - bank.distance[rows] / 200., 0., 1.)
    return np.column_stack([bank.calls[rows, 0], proximity_for_fit, observed, physical])


def fit(data, project):
    cohort, summary, sites = [], {}, set()
    for day in EARLY:
        bank = read_bank(data, day, "train")
        old_calls, _ = read_rd(data, day, "train")
        np.testing.assert_array_equal(bank.calls, old_calls)
        rows, label, _ = labelled(data, project, day, bank.calls)
        a = (label > 0) & (bank.distance[rows] <= 200.)
        relevant, y = rows[a], label[a] == 2
        keys = set(map(int, bank.group[relevant]))
        assert -1 not in keys
        sites |= keys
        cohort.append((bank, relevant, y))
        summary[day] = dict(search_candidates=len(bank.calls), near_known_ship=int(y.sum()),
                            near_explicit_nonship=int((~y).sum()), distinct_catalogue_groups=len(keys),
                            near_known_with_direction=int(bank.direction["supported"][relevant].sum()))
    y = np.concatenate([record[-1] for record in cohort])
    classifiers, methods = {}, {}
    if len(np.unique(y)) == 2:
        for arm in HEADS:
            x = np.concatenate([measured(bank, rows, arm) for bank, rows, _ in cohort])
            center, std = x.mean(0), x.std(0)
            std[std <= 1e-9] = 1.
            z = (x - center) / std
            clf = LogisticRegression(C=1., class_weight="balanced", solver="lbfgs", tol=1e-9, max_iter=250).fit(z, y)
            assert clf.n_iter_[0] < 250
            classifiers[arm] = (center, std, clf)
            methods[arm] = dict(parameter_slots=z.shape[1] + 1, steps=int(clf.n_iter_[0]),
                                training_accuracy=float(clf.score(z, y)),
                                nonzero_input_dimensions=int(np.count_nonzero(x.std(0))))
    report = dict(data=summary, arms=methods, known_ships=int(y.sum()), explicit_nonships=int((~y).sum()),
                  pooled_training_site_count=len(sites), selected_radius_m=200)
    return classifiers, sites, report


def penalties(bank, models):
    direct = distance_weight(bank.distance)
    true_control, shifted_control = position_controls(bank.distance, bank.shifted, bank.comparable)
    out = {"distance": direct, "stable_distance": distance_weight(bank.stable),
           "distance_on_controls": true_control, "shifted_control": shifted_control}
    near = direct > 0.
    for arm, (mean, std, clf) in models.items():
        x = measured(bank, near, arm)
        y = clf.predict_proba((x - mean) / std)[:, 1] if len(x) else np.empty(0)
        p = np.zeros(len(bank.calls))
        p[near] = direct[near] * (1. - y)
        out[arm] = p
    return out


def estimates(calls, penalty, method, width, distance):
    if method == "hard_50m":
        return calls[distance > HARD]
    if method == "original" or width == 0.:
        return calls
    return apply(calls, penalty[method], width)
