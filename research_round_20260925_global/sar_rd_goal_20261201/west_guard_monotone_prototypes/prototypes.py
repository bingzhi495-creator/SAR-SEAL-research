"""July-only monotone candidate ranking with ship lower-orthant prototypes."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CONDITION = PUBLIC / "west_score_conditional_normalization"
GUARD = PUBLIC / "west_short_vh_guard_iq_prediction"
ARMS = ("original", "nonnegative_linear", "all_ship_orthants", "zero_known_nonship_orthants")
AXES = ("scene_conditional", "pooled_conditional")
TEMPERATURE = .25
L2 = .01


def envelope(x, prototypes):
    gaps = x[:, None, :] - prototypes[None, :, :]
    smooth_min = -TEMPERATURE * (logsumexp(-gaps / TEMPERATURE, axis=2) - np.log(x.shape[1]))
    return smooth_min.max(axis=1)


def irredundant(p):
    unique = np.unique(p, axis=0)
    weaker = unique[:, None, :] >= unique[None, :, :]
    strict = unique[:, None, :] > unique[None, :, :]
    has_predecessor = (weaker.all(axis=2) & strict.any(axis=2)).any(axis=1)
    return unique[~has_predecessor]


def group_rows(x, threshold):
    high = x[:, 0] >= threshold
    conditional = np.isfinite(x[:, 1])
    guard = np.isfinite(x[:, 3])
    return high.astype(int) * 4 + conditional.astype(int) * 2 + guard.astype(int)


def nonnegative(x, y):
    x = np.column_stack((np.ones(len(x)), np.nan_to_num(x, nan=0.0)))
    weight = np.where(y, .5 / y.sum(), .5 / (~y).sum())

    def objective(beta):
        z = x @ beta
        loss = weight @ (np.logaddexp(0.0, z) - y * z) + L2 * (beta[1:] @ beta[1:])
        grad = x.T @ (weight * (expit(z) - y))
        grad[1:] += 2 * L2 * beta[1:]
        return loss, grad

    outcome = minimize(objective, x0=np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                       bounds=[(None, None), *([(0, None)] * (x.shape[1] - 1))],
                       options={"maxiter": 300, "ftol": 1e-12})
    assert outcome.success, outcome.message
    return outcome.x, int(outcome.nit)


def read(path):
    return json.loads(path.read_bytes())


class Model:
    def __init__(self, condition, guard, models, train_stats, pooled, signs, cut):
        self.condition = condition
        self.guard = guard
        self.models = models
        self.train_stats = train_stats
        self.pooled = pooled
        self.signs = signs
        self.threshold = cut
        self.suppliers = {}

    def measurements(self, r, project, data, day, matrix):
        stats = self.train_stats[day] if day in self.train_stats else self.condition["describe"](matrix)
        views = self.condition["designs"](matrix, stats, self.pooled)
        learned = np.full((len(matrix.calls), len(AXES)), np.nan)
        for j, arm in enumerate(AXES):
            learned[matrix.valid, j] = self.models[arm].decision_function(views[arm][matrix.valid])
        raw = self.guard["measure"](r, project, data, day, matrix.calls)
        return np.column_stack((matrix.calls[:, 0], learned, raw * self.signs))

    def finish(self, raw_train, known_rows, known_y):
        low, self.center, high = np.nanquantile(raw_train, [.25, .50, .75], axis=0)
        self.spread = np.maximum(high - low, .125)
        x = raw_train[known_rows]
        groups = group_rows(x, self.threshold)
        z = (x - self.center) / self.spread
        summary = {}
        for group in range(8):
            take = groups == group
            if not take.any():
                continue
            mask = np.isfinite(z[take]).all(axis=0)
            assert np.isfinite(z[take]).sum() == len(z[take]) * mask.sum()
            good = z[take & known_y][:, mask]
            bad = z[take & ~known_y][:, mask]
            all_ship = irredundant(good)
            open_count = (bad[:, None, :] >= good[None, :, :]).all(axis=2).sum(axis=0)
            pruned = irredundant(good[open_count == 0]) if len(bad) else good[:0]
            ready = bool(len(pruned))
            summary[str(group)] = {
                "ships": len(good), "explicit_nonships": len(bad), "pareto_ship_prototypes": len(all_ship),
                "zero_known_nonship_prototypes": len(pruned), "active": ready,
            }
            if ready:
                self.suppliers[group] = (mask, all_ship, pruned)
        ready = np.isin(groups, list(self.suppliers))
        self.weights, iterations = nonnegative(z[ready], known_y[ready])
        assert np.all(self.weights[1:] >= 0)
        return summary, iterations

    def predict(self, values):
        groups = group_rows(values, self.threshold)
        z = (values - self.center) / self.spread
        output = np.full((len(values), 3), np.nan)
        for group, (mask, all_ship, pruned) in self.suppliers.items():
            rows = groups == group
            if not rows.any():
                continue
            x = z[rows]
            output[rows, 0] = self.weights[0] + np.nan_to_num(x, nan=0.0) @ self.weights[1:]
            output[rows, 1] = envelope(x[:, mask], all_ship)
            output[rows, 2] = envelope(x[:, mask], pruned)
        return output


def prepare_training(r, project, data):
    condition = runpy.run_path(str(CONDITION / "condition.py"))
    guard = runpy.run_path(str(GUARD / "guard_iq.py"))
    models, stats, pooled, train, previous_fit = condition["fit"](r.engine, project, data)
    guard_models, guard_fit = guard["fit"](r, project, data)
    assert previous_fit == read(CONDITION / "lock.json")["training"]
    assert guard_fit == read(GUARD / "lock.json")["training"]
    sign = np.sign([head.coef_[0, 1] for _, head in guard_models])
    assert tuple(sign) == (-1., -1., 1.)
    model = Model(condition, guard, models, stats, pooled, sign, r.CUT)
    measurements, rows, labels = [], [], []
    offset = 0
    fact = {}
    for day, matrix in train.items():
        cal_calls = r.engine.original(data, day, "full")
        assert not (set(map(tuple, matrix.calls[:, 1:])) & set(map(tuple, cal_calls[:, 1:])))
        measured = model.measurements(r, project, data, day, matrix)
        indices, roles, _ = r.engine.labelled(data, project, day, matrix.calls)
        valid = roles > 0
        rows.append(indices[valid] + offset)
        is_ship = roles[valid] == 2
        labels.append(is_ship)
        fact[day] = {"ships": int(is_ship.sum()), "explicit_nonships": int((~is_ship).sum()),
                     "calibration_center_overlap": 0}
        offset += len(measured)
        measurements.append((day, measured))
    return model, measurements, np.concatenate(rows), np.concatenate(labels), fact


def fit(r, project, data):
    model, measurements, rows, labels, fact = prepare_training(r, project, data)
    summary, iterations = model.finish(np.vstack([values for _, values in measurements]), rows, labels)
    return model, {"fit_dates": fact, "groups": summary, "linear_solver_steps": iterations,
                   "parameters_linear": len(model.weights), "conditional_and_guard_heads_reproduced": True,
                   "late_refs_used": False}


def frames(r, cfar, project, data, day, model):
    matrix = model.condition["load_matrix"](r.engine, data, project, day, "full")
    values = model.predict(model.measurements(r, project, data, day, matrix))
    graph, _, _ = cfar.attach(r, data, project, day, "full", (matrix.calls, matrix.calls, None),
                              day in model.condition["EARLY"])
    print(day, len(matrix.calls), int(np.isfinite(values[:, 0]).sum()), flush=True)
    return graph, matrix.calls, values


def run(project, data, destination):
    spec = spec_from_file_location("_prototype_replay", PUBLIC / "west_rd_path_prominence/path_prominence.py")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.ARMS = replay.scene.ARMS = ARMS
    replay.HERE = HERE
    replay.fit, replay.frames = fit, frames
    replay.run(project, data, destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        from hashlib import sha256

        files = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_west_monotone_prototypes_") as temporary:
            out = Path(temporary)
            run(args.project, args.data, out)
            assert all((out / name).read_bytes() == (HERE / name).read_bytes() for name in files)
        receipt = {"byte_exact": {name: sha256((HERE / name).read_bytes()).hexdigest() for name in files}}
        (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
