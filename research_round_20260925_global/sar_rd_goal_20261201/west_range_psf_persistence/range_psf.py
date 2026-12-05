"""Frozen, held-half VH range-footprint check on registered West alarms."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724", "20200824", "20200910")
ARMS = ("center_only", "phase_free_second", "shuffled_second", "true_second", "score_only_same_support")
COL = np.arange(-8, 9)
PRIMARY = np.arange(-3, 3.01, .25)
SECONDARY = np.arange(-6, 7)
WIDTHS = (.65, .75, .85, .95)
TAPERS = (0., .46)
EASY = 1e-30
SEEDS = (551, 877)


def profile(pos, width, taper):
    x = width * (COL - np.asarray(pos)[..., None])
    v = (1 - taper) * np.sinc(x) + .5 * taper * (np.sinc(x - 1) + np.sinc(x + 1))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


META = [(float(p), w, t) for w in WIDTHS for t in TAPERS for p in PRIMARY]
H0 = np.array([profile(p, w, t) for p, w, t in META])
H1 = []
for i, (_, w, t) in enumerate(META):
    q = profile(SECONDARY, w, t)
    q -= (q @ H0[i])[:, None] * H0[i]
    H1.append(q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=EASY))
H1 = np.array(H1)
ADMITTED = np.abs(SECONDARY - np.array([p for p, _, _ in META])[:, None]) >= 3


def measure_half(train, held, direction):
    initial = train @ H0.T
    primary_id = np.argmax(np.sum(np.abs(initial) ** 2, axis=1), axis=1)
    h0 = H0[primary_id]
    t0 = np.sum(train * h0[:, None], axis=2)
    v0 = np.sum(held * h0[:, None], axis=2)
    guard_t = np.mean(np.abs(train[:, :, [0, 1, 2, 14, 15, 16]]) ** 2, axis=(1, 2))
    guard_v = np.mean(np.abs(held[:, :, [0, 1, 2, 14, 15, 16]]) ** 2, axis=(1, 2))
    den = np.sum(np.abs(held) ** 2, axis=(1, 2)).clip(min=EASY)
    scale = (np.sum(np.abs(t0) ** 2, axis=1) + len(train[0]) * guard_t).clip(min=EASY)
    center = 10 * np.log10((np.mean(np.abs(v0) ** 2, axis=1) + EASY) / (guard_v + EASY))
    shapes = H1[primary_id]
    t1 = train @ shapes.swapaxes(1, 2)
    v1 = held @ shapes.swapaxes(1, 2)
    admissible = ADMITTED[primary_id]
    candidates = np.arange(len(train))

    band = np.argmax(np.where(admissible, np.sum(np.abs(t1) ** 2, axis=1), -np.inf), axis=1)
    magnitude = (np.sum(np.abs(v1[candidates, :, band]) ** 2, axis=1) - len(held[0]) * guard_v) / den

    def gain(learn, test):
        coefficient = np.sum(t0.conj()[:, :, None] * learn, axis=1) / scale[:, None]
        band = np.argmax(np.where(admissible, np.abs(coefficient), -np.inf), axis=1)
        predicted = v0 * coefficient[candidates, band, None]
        observed = test[candidates, :, band]
        return np.sum(2 * np.real(predicted.conj() * observed) - np.abs(predicted) ** 2, axis=1) / den

    rng = np.random.default_rng(SEEDS[direction])
    wrong = gain(t1[:, rng.permutation(train.shape[1])], v1[:, rng.permutation(held.shape[1])])
    return np.column_stack((center, magnitude, wrong, gain(t1, v1)))


def estimates(samples):
    z = np.asarray(samples, dtype=np.complex128)
    if z.ndim != 3 or z.shape[1:] != (64, 17):
        raise ValueError("Expected 64 actual pulses × 17 registered range samples")
    return (measure_half(z[:, :32], z[:, 32:], 0) + measure_half(z[:, 32:], z[:, :32], 1)) / 2


def selfcheck():
    rng = np.random.default_rng(903)
    a = (rng.standard_normal((5, 64)) + 1j * rng.standard_normal((5, 64)))[:, :, None]
    h0, h1 = profile(0, .75, .46), profile(5, .75, .46)
    one = a * h0
    two = a * (h0 + (.35 + .2j) * h1)
    vanished = two.copy()
    vanished[:, 32:] = one[:, 32:]
    same, extended, transient = map(estimates, (one, two, vanished))
    assert np.max(np.abs(same[:, 3])) < 1e-22
    assert np.min(extended[:, 3]) > .08
    assert np.min(extended[:, 3] - extended[:, 2]) > .08
    assert np.max(transient[:, 3]) < .01
    np.testing.assert_allclose(extended, estimates(two * (2 + 7j)), atol=1e-11)
    return {
        "one_center_true_gain_range": [float(same[:, 3].min()), float(same[:, 3].max())],
        "two_centers_true_gain_range": [float(extended[:, 3].min()), float(extended[:, 3].max())],
        "two_centers_shuffled_gain_range": [float(extended[:, 2].min()), float(extended[:, 2].max())],
        "one_half_second_max_true_gain": float(transient[:, 3].max()),
    }


def existing_reader(guard, r, project, data, day, calls):
    """Reuse the previous full-support chip picker for the four output columns."""
    xy, lon, lat, zone = guard.ground_positions(r, project, data, day, calls[:, 1:].astype(int))
    result = np.full((len(xy), 4), np.nan)
    best = np.full(len(xy), -np.inf)
    for raw, geo, ids, row, center, x in guard.chip_centers(
            r, guard.BASE.source_dir(project, day), day, xy, lon, lat, zone):
        valid = geo.valid(center, x)
        ids, row, center, x = ids[valid], row[valid], center[valid], x[valid]
        tt, xx, _, _, present = guard.window_parts(geo, center, x, 64, 17)
        room = np.minimum.reduce((row, 511-row, center-32, len(raw)-center-32, x-8, 503-x))
        keep = np.flatnonzero(present & (room > best[ids]))
        for ind in np.array_split(keep, max(1, (len(keep) + 63) // 64)):
            values = raw[tt[ind, :, None], xx[ind, None]]
            halves = values[..., 7:10].reshape(len(ind), 2, 32, 3)
            good = (np.isfinite(values).all(axis=(1, 2))
                    & np.any(halves != 0, axis=(2, 3)).all(axis=1)
                    & np.any(values[..., guard.SIDES] != 0, axis=(1, 2)))
            if good.any():
                result[ids[ind[good]]] = estimates(values[good])
                best[ids[ind[good]]] = room[ind[good]]
    return result


def model_input(calls, v, column):
    x = np.column_stack((calls[:, 0], v[:, 0]))
    return x if column == 0 else np.column_stack((x, v[:, column]))


def run(project, data, destination):
    receipt = selfcheck()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    sys.path[:0] = [str(PUBLIC / s) for s in ("west_short_vh_guard_iq_prediction", "west_guard_timing_loss_budget")]
    import guard_iq as guard
    import loss_budget as scoring

    scoring.ARMS = ARMS
    scoring.BUDGETS = (0, 1, 2)
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))

    fit, input_calls, target, models = {}, [], [], []
    all_v = []
    for day in DAYS[:2]:
        bank = r.engine.open_bank(data, project, day, "train")
        cal = r.engine.original(data, day, "full")
        assert not set(map(tuple, bank.calls[:, 1:])).intersection(map(tuple, cal[:, 1:]))
        ids, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        known = roles > 0
        calls, roles = bank.calls[ids[known]], roles[known]
        v = existing_reader(guard, r, project, data, day, calls)
        good = np.isfinite(v).all(axis=1)
        all_v.append(v[good])
        input_calls.append(calls[good])
        target.append(roles[good] == 1)
        fit[day] = {"ship": int(np.sum(roles[good] == 2)), "nonship": int(np.sum(roles[good] == 1))}
    y, calls, v = np.concatenate(target), np.vstack(input_calls), np.vstack(all_v)
    for col, arm in enumerate(ARMS[:-1]):
        x = model_input(calls, v, col)
        scale = StandardScaler().fit(x)
        head = LogisticRegression(C=1., class_weight="balanced", max_iter=300, tol=1e-8)
        head.fit(scale.transform(x), y)
        assert head.n_iter_[0] < head.max_iter
        fit[arm] = {"fit_parameters": x.shape[1] + 1, "iterations": int(head.n_iter_[0])}
        models.append((scale, head))

    def frame(day):
        original = r.engine.original(data, day, "full")
        high = original[original[:, 0] >= r.CUT]
        v = existing_reader(guard, r, project, data, day, high)
        good = np.isfinite(v).all(axis=1)
        z = np.full((len(high), len(ARMS)), np.nan)
        for j, (scale, head) in enumerate(models):
            z[good, j] = head.decision_function(scale.transform(model_input(high[good], v[good], j)))
        z[good, -1] = -high[good, 0]
        graph, _, _ = cfar.attach(r, data, project, day, "full", (original, high, None), day in DAYS[:2])
        print(day, len(high), int(good.sum()), flush=True)
        return graph, high, z, v

    early = {day: frame(day)[:3] for day in DAYS[:2]}
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    locks = scoring.calibration(r, early, n, area)
    lock = {"protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "training": fit, "selfcheck": receipt, "calibration": locks,
            "late_read_before_lock": False, "formal_confirmation_scored": False}
    r.engine.save(destination/"lock.json", lock)
    print("July locked", flush=True)

    receipts = {day: frame(day) for day in DAYS[2:]}
    late = {day: row[:3] for day, row in receipts.items()}
    area, n = r.engine.SCOPES["full"]
    reference = {day: len(graph.ship_ids) for day, (graph, _, _) in late.items()}
    assert sum(reference.values()) == n
    base_mark = scoring.prior.marked(late, 0, None)
    base_ids = scoring.prior.ships(base_mark)
    base = scoring.outcome(r, late, base_ids, base_mark, n, area, reference)
    assert (base["combined"]["tp"], base["combined"]["fp"]) == (136, 631)
    support = {}
    for day, (graph, high, z, v) in receipts.items():
        found = {graph.order[tuple(row[1:])]: i for i, row in enumerate(high)}
        roles = np.full(len(high), "", dtype="<U20")
        for _, label, _, ix in base_mark[day]:
            roles[found[ix]] = label
        known = np.isin(roles, ["tp", "explicit_nonship"]) & np.isfinite(v).all(axis=1)
        y = roles[known] == "tp"
        support[day] = {
            "original_high": len(high), "common_support": int(np.isfinite(v).all(axis=1).sum()),
            "all_unsupported_roles": {label: int(np.sum((roles == label) & ~np.isfinite(v).all(axis=1)))
                                      for label in np.unique(roles)},
            "known_ship_and_nonship": [int(y.sum()), int((~y).sum())],
            "known_auroc_original": float(roc_auc_score(y, high[known, 0])),
            "known_auroc_by_risk": {arm: float(roc_auc_score(y, -z[known, j]))
                                    for j, arm in enumerate(ARMS)},
            "measurement_median_by_role": {label: np.median(v[known & (roles == label)], axis=0).tolist()
                                           for label in ("tp", "explicit_nonship")},
        }
    points = {}
    for budget, gates in locks["gates"].items():
        points[budget] = {
            arm: scoring.outcome(r, late, base_ids, scoring.prior.marked(late, col, gates[arm]["cut"]),
                                 n, area, reference)
            for col, arm in enumerate(ARMS)
        }
    r.engine.save(destination/"results.json", {"area_km2": area, "reference_ships": n, "original": base,
                 "budgets": points, "support": support,
                 "lock_sha256": sha256((destination/"lock.json").read_bytes()).hexdigest(),
                 "formal_confirmation_scored": False})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selfcheck", action="store_true")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("project", nargs="?", type=Path)
    cli.add_argument("data", nargs="?", type=Path)
    args = cli.parse_args()
    if args.selfcheck:
        print(selfcheck())
    elif args.verify:
        import json

        assert args.project and args.data
        files = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="west_range_psf_verify_") as scratch:
            destination = Path(scratch)
            run(args.project, args.data, destination)
            assert all((HERE / name).read_bytes() == (destination / name).read_bytes() for name in files)
        result = {"byte_exact_sha256": {name: sha256((HERE / name).read_bytes()).hexdigest()
                                        for name in files}}
        (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert args.project and args.data and not (HERE/"lock.json").exists()
        run(args.project, args.data, HERE)

