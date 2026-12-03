"""Train and lock an RD-only aperture-change × local-scale postprocessor."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from aperture_mix import ARMS, RD_CUT, WIDTHS, correction, designs, swap

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BANK = "west_nested_rd_rerank"
TRAIN_DAY = "20200724"
sys.path[:0] = [str(PUBLIC / k) for k in ("west_rd_budget_integer", "west_rd_focused_fusion")]
from study_budget import (EARLY, EDGE, EXPECTED_TRAIN_AND_LOCK, LATE, MODES, RETRO,
                          SCOPES, audit, choose, earlier_score, original, points,
                          rank_inputs, references, save, scene_for, sphere, two_dates)
from fit_budget import labelled, open_bank
from fusion import fit_linear
from study_fusion import scene

MODELS = ("original", "catalogue", *ARMS, *("catalogue_" + k for k in ARMS))


@dataclass
class Signals:
    calls: np.ndarray
    support: np.ndarray
    models: dict


def by_scope(data, project, day, scopes):
    ordinary = {k: open_bank(data, project, day, k) for k in scopes}
    if day != TRAIN_DAY and day in EARLY:
        return {k: Signals(b.calls, np.zeros(len(b.calls), bool), {}) for k, b in ordinary.items()}
    with np.load(audit.ordinary(data / BANK / f"{day}_features.npz"), allow_pickle=False) as measured:
        candidates = []
        for scope, b in ordinary.items():
            np.testing.assert_array_equal(b.calls, measured[f"{scope}_calls"])
            spectra = measured[f"{scope}_features"]
            use = b.valid & measured[f"{scope}_measured"]
            assert np.all(np.isfinite(spectra))
            candidates.append((b.calls, use, designs(b.variables, spectra)))
    full_rows = np.vstack([r[0] for r in candidates])
    full_support = np.concatenate([r[1] for r in candidates])
    stack = np.vstack([r[2]["coupled"][:, -4:] for r in candidates])
    _, indices, inverse = np.unique(full_rows[:, 1:], axis=0, return_index=True, return_inverse=True)
    agreed = indices[inverse]
    np.testing.assert_array_equal(full_rows[agreed], full_rows)
    np.testing.assert_array_equal(full_support[agreed], full_support)
    np.testing.assert_array_equal(stack[agreed], stack)
    shuffled = swap(stack[indices], full_support[indices], full_rows[indices, 0], day)
    start = 0
    result = {}
    for scope, (calls, use, matrices) in zip(scopes, candidates, strict=True):
        other = shuffled[inverse[start:start+len(calls)]]
        matrices["wrong_object"] = np.column_stack((matrices["coupled"][:, :-4], other))
        result[scope] = Signals(calls, use, matrices)
        start += len(calls)
    return result


def fit(data, project):
    f = by_scope(data, project, TRAIN_DAY, ("train",))["train"]
    indices, roles, _ = labelled(data, project, TRAIN_DAY, f.calls)
    ok = f.support[indices] & (roles != 0)
    w, runs = {}, {}
    for key in ARMS:
        x = f.models[key][indices[ok]]
        assert x.shape[-1] == 19
        w[key], stats = fit_linear(x, np.where(roles[ok] == 2, 1., -1.))
        runs[key] = dict(**stats, coefficients_sha256=sha256(w[key].astype("<f8").tobytes()).hexdigest())
    role_counts = lambda a: {name: int(np.sum(a == i)) for i, name in enumerate(("weak_excluded", "nonship", "ship"))}
    return w, dict(capacity=19, training_date=TRAIN_DAY, input_label_roles=role_counts(roles),
                   used_label_roles=role_counts(roles[ok]), heads=runs)


def settings(model):
    return (0.,) if model in ("original", "catalogue") else WIDTHS


def candidate_rows(frame, model, width, parameters, historic):
    if width and frame.models:
        key = model.removeprefix("catalogue_")
        calls = correction(frame.calls, frame.support, frame.models[key], parameters[key], width)
    else:
        calls = frame.calls
    return calls[~historic] if model.startswith("catalogue") else calls


def calibration(data, project, output):
    weights, fitted = fit(data, project)
    ships, area = EXPECTED_TRAIN_AND_LOCK
    cal = {}
    for d in EARLY:
        frame = by_scope(data, project, d, ("full",))["full"]
        truth, grid = references(project, data, d)
        positions = sphere(frame.calls, grid)
        graph, _ = scene(frame.calls, positions, truth)
        cal[d] = frame, graph, two_dates(project, positions)
    assert sum(len(graph.ship_ids) for _, graph, _ in cal.values()) == ships
    trials = {}
    for model in MODELS:
        trials[model] = []
        for width in settings(model):
            marks = rank_inputs({d: g.mark(candidate_rows(f, model, width, weights, h)) for d, (f, g, h) in cal.items()})
            trials[model].append(dict(strength=width, **points(marks, ships, area, MODES)))
    selected = {m: {mode: choose(t, mode) for mode in MODES} for m, t in trials.items()}
    before = audit.read(EDGE / "lock.json")["locked"]
    assert all(selected[k] == before[k] for k in ("original", "catalogue"))
    ranges = {d: dict(calls=len(f.calls), joint=int(f.support.sum()), ships=len(g.ship_ids))
              for d, (f, g, _) in cal.items()}
    save(output, dict(fit=fitted, calibration=ranges, thresholds=selected, trials=trials,
                      script_sha256={x: sha256((HERE / x).read_bytes()).hexdigest()
                                     for x in ("aperture_mix.py", "study.py", "PROTOCOL_ZH.md")},
                      late_references_before_lock=False, formal_confirmation_scored=False))


def unique_at(graph, marks, threshold):
    if threshold is None:
        return 0
    emitted = np.asarray([m[-1] for m in marks if m[0] >= threshold], dtype=int)
    if not len(emitted):
        return 0
    positions = np.asarray([xy for _, xy in graph.events])
    distance, ids = cKDTree(positions).query(graph.positions[emitted], k=2)
    ships = np.asarray([r == "ship" for r, _ in graph.events])
    good = (distance[:, 0] <= 120.) & (distance[:, 1] > 200.) & ships[ids[:, 0]]
    return len(np.unique(ids[good, 0]))


def historical(data, project, lockfile, output):
    locked = audit.read(lockfile)
    assert locked["late_references_before_lock"] is False and locked["formal_confirmation_scored"] is False
    assert all(sha256((HERE / k).read_bytes()).hexdigest() == v for k, v in locked["script_sha256"].items())
    params, fit_info = fit(data, project)
    assert fit_info == locked["fit"]
    views = {d: by_scope(data, project, d, ("full", "sub")) for d in LATE}
    old = audit.read(EDGE / "results.json")["scopes"]
    summary = {}
    for scope, (area, ships) in SCOPES.items():
        test = {}
        for d in LATE:
            f = views[d][scope]
            origin = audit.origin(data, d, original(data, d, "full"))
            reference = audit.references(project, data, d, origin)[scope]
            graph = scene_for(f.calls, reference, origin)
            test[d] = f, graph, two_dates(project, graph.positions)
        assert sum(len(g.ship_ids) for _, g, _ in test.values()) == ships
        results = {}
        for arm in MODELS:
            def collect(width):
                return {d: graph.mark(candidate_rows(f, arm, width, params, h)) for d, (f, graph, h) in test.items()}
            fixed, retro, strict, supported = {}, {}, {}, {}
            for mode, value in locked["thresholds"][arm].items():
                threshold = None if value["point"] is None else value["point"]["threshold"]
                observed = collect(value["strength"])
                marked = rank_inputs(observed)
                fixed[mode] = earlier_score.snapshot(marked, threshold, ships, area)
                strict[mode] = sum(unique_at(test[d][1], m, threshold) for d, m in observed.items())
                if mode == "cal_recall80":
                    retro = points(marked, ships, area, RETRO)
            for width in (0., 1.):
                rows = rank_inputs(collect(width if arm not in ("original","catalogue") else 0.))
                supported[str(width)] = dict(common=earlier_score.snapshot(rows, RD_CUT, ships, area),
                                              retrospective=points(rows, ships, area, RETRO))
            results[arm] = dict(locked=fixed, retrospective=retro, fixed_width=supported, unique_120m=strict)
        for arm in ("original", "catalogue"):
            assert all(results[arm][k] == old[scope]["methods"][arm][k] for k in ("locked", "retrospective"))
        coverage = {d: dict(total=len(f.calls), supported=int(f.support.sum()),
                       high_supported=int((f.support & (f.calls[:, 0]>=RD_CUT)).sum()),
                       high_total=int((f.calls[:, 0]>=RD_CUT).sum())) for d,(f, _, _) in test.items()}
        summary[scope] = dict(area_km2=area, ships=ships, area_extra_budget=int(area//1000),
                              coverage=coverage, methods=results)
    save(output, dict(scopes=summary, lock_sha256=sha256(lockfile.read_bytes()).hexdigest(),
                      same_geometry_both_scopes=True, formal_confirmation_scored=False))


def verify(data, project):
    with TemporaryDirectory(prefix="west_rd_aperture_scale_") as workspace:
        lock = Path(workspace) / "lock.json"
        result = Path(workspace) / "results.json"
        calibration(data, project, lock)
        historical(data, project, lock, result)
        recorded = {}
        for item in (lock, result):
            assert item.read_bytes() == (HERE / item.name).read_bytes()
            recorded[item.name] = sha256(item.read_bytes()).hexdigest()
        save(HERE / "verification.json", dict(byte_exact=recorded, original_baselines_exact=True,
                                              formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "replay", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    lock = HERE / "lock.json"
    if args.phase == "calibrate":
        calibration(args.data, args.project, lock)
    elif args.phase == "replay":
        historical(args.data, args.project, lock, HERE / "results.json")
    else:
        verify(args.data, args.project)

