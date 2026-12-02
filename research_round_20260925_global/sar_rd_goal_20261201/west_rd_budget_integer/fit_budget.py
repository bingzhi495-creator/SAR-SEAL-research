"""A bounded physical RD score with exact empirical counting constraints."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in ("west_grd_polar_contrast", "west_paired_identity_distill")]
from heads import audit, labelled, read_calls
from extract_polar import ORIGINAL_HIGH
from student import read_rd

EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
DESIGNS = ("score_control", "physical", "scrambled")
OBJECTIVES = ("known_budget3", "recall80")
CAP = 1.75
WIDE_CAP = 3.5
MARGIN = .05
TIME_LIMIT = 20.
NODE_LIMIT = 12000
SEED = 80317


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def save(file, result):
    file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


@dataclass
class Bank:
    calls: np.ndarray
    valid: np.ndarray
    variables: np.ndarray
    shuffled: np.ndarray


def channels(raw):
    near = raw[:, 2:6].reshape(-1, 2, 2)
    far = raw[:, 6:10].reshape(-1, 2, 2)
    joint = near[:, :, 0].mean(axis=1)
    scale = joint - far[:, :, 0].mean(axis=1)
    compactness = (near[:, :, 0] - near[:, :, 1]).mean(axis=1)
    polar = near[:, 1, 0] - near[:, 0, 0]
    coupling = scale * compactness
    return np.column_stack((joint, scale, compactness, polar, coupling))


def permute(x, valid, z, day):
    shuffled = x.copy()
    bins = np.floor(z / .5).astype(int)
    for layer in np.unique(bins[valid]):
        idx = np.flatnonzero(valid & (bins == layer))
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(day), int(layer) % 2**32]))
        shuffled[idx] = x[rng.permutation(idx)]
    return shuffled


def open_bank(data, project, day, scope):
    if day not in (*EARLY, *LATE) or scope not in ("train", "full", "sub"):
        raise ValueError("Unexpected ordinary development date or region")
    path = audit.ordinary(data / "rd_local_scale_rank" / f"{day}_features.npz")
    with np.load(path, allow_pickle=False) as f:
        def read_scope(name):
            return tuple(f[f"{name}_{key}"] for key in ("calls", "features", "valid"))

        requested = read_scope(scope)
        if day in EARLY:
            calls, raw, valid = requested
            physical = channels(raw)
            swapped = permute(physical, valid, calls[:, 0], day)
        else:
            full, full_features, full_valid = read_scope("full")
            sub, sub_features, sub_valid = read_scope("sub")
            indices = {tuple(rc): i for i, rc in enumerate(full[:, 1:])}
            assert len(indices) == len(full)
            from_full = np.asarray([indices.get(tuple(rc), -1) for rc in sub[:, 1:]])
            shared = from_full >= 0
            np.testing.assert_array_equal(full[from_full[shared]], sub[shared])
            np.testing.assert_array_equal(full_features[from_full[shared]], sub_features[shared])
            np.testing.assert_array_equal(full_valid[from_full[shared]], sub_valid[shared])
            from_full[~shared] = len(full) + np.arange((~shared).sum())
            all_calls = np.vstack((full, sub[~shared]))
            all_raw = np.vstack((full_features, sub_features[~shared]))
            all_valid = np.r_[full_valid, sub_valid[~shared]]
            all_physics = channels(all_raw)
            all_swapped = permute(all_physics, all_valid, all_calls[:, 0], day)
            chosen = slice(0, len(full)) if scope == "full" else from_full
            calls, raw, valid = all_calls[chosen], all_raw[chosen], all_valid[chosen]
            for a, b in zip((calls, raw, valid), requested, strict=True):
                np.testing.assert_array_equal(a, b)
            physical, swapped = all_physics[chosen], all_swapped[chosen]
    expected = read_rd(data, day, scope)[0] if scope == "train" else read_calls(data, project, day, scope)[0]
    np.testing.assert_array_equal(calls, expected)
    common = np.column_stack((calls[:, 0], raw[:, :2].mean(axis=1)))
    assert raw.shape == (len(calls), 10) and valid.dtype == bool and np.isfinite(raw).all()
    return Bank(calls, valid, np.column_stack((common, physical)), np.column_stack((common, swapped)))


def transform(values, other, mean, spread, family):
    source = other if family == "scrambled" else values
    x = np.tanh((source - mean) / spread)
    z, cover = x[:, :2].T
    if family == "score_control":
        x[:, 2:] = np.column_stack((z*z, z**3, cover*cover, z*cover, (z+cover)/2))
    return np.column_stack((np.ones(len(x)), x))


def optimize(phi, baseline, positive, objective, *, cap=CAP, margin=MARGIN, cutoff=ORIGINAL_HIGH):
    """Certified-on-completion empirical count optimization, with per-row tight relaxation."""
    n, p = phi.shape
    assert np.all(np.abs(phi) <= 1) and len(baseline) == len(positive) == n
    upper = np.r_[np.full(2 * p, cap), np.ones(n)]
    score = np.arange(2 * p)
    flags = 2 * p + np.arange(n)
    delta = np.column_stack((phi, -phi))
    limit = np.where(positive, baseline - cutoff - margin, cutoff - margin - baseline)
    slack = np.maximum(cap - limit, 0.)
    A = np.zeros((n + 2, len(upper)))
    A[:n, score] = np.where(positive[:, None], -delta, delta)
    A[np.arange(n), flags] = np.where(positive, slack, -slack)
    A[n, score] = 1.
    if objective == "known_budget3":
        A[n + 1, flags[~positive]] = 1.
        group_bound = 3.
        loss = np.where(positive, -1., 1e-5)
    else:
        A[n + 1, flags[positive]] = -1.
        group_bound = -((4 * int(positive.sum()) + 4) // 5)
        loss = np.where(positive, -1e-4, 1.)
    constraint = LinearConstraint(csr_matrix(A), -np.inf,
                                  np.r_[limit + np.where(positive, slack, 0.), cap, group_bound])
    result = milp(np.r_[np.full(2 * p, .001), loss], integrality=np.r_[np.zeros(2 * p), np.ones(n)],
                  bounds=Bounds(np.zeros(len(upper)), upper), constraints=constraint,
                  options=dict(node_limit=NODE_LIMIT, time_limit=TIME_LIMIT, mip_rel_gap=0.))
    stats = dict(status=int(result.status), message=result.message, certified_optimal=result.status == 0,
                 objective_bound=None, incumbent=None, coefficient_slots=p,
                 unavoidable_negative=int(np.sum(~positive & (baseline - cap > cutoff - margin))),
                 impossible_positive=int(np.sum(positive & (baseline + cap < cutoff + margin))))
    if result.mip_dual_bound is not None and np.isfinite(result.mip_dual_bound):
        stats["objective_bound"] = float(result.mip_dual_bound)
    if result.x is None:
        return None, stats
    param = result.x[:p] - result.x[p:2*p]
    flags_actual = np.rint(result.x[flags]).astype(bool)
    np.testing.assert_allclose(result.x[flags], flags_actual, atol=1e-6)
    assert np.all(A @ result.x <= constraint.ub + 2e-6)
    assert np.abs(param).sum() <= cap + 2e-6
    s = baseline + phi @ param
    accepted = (s >= cutoff)
    safe = s >= cutoff + margin - 2e-6
    unsafe = s > cutoff - margin + 2e-6
    assert (safe[positive & flags_actual]).all()
    assert not unsafe[~positive & ~flags_actual].any()
    stats["incumbent"] = dict(objective=float(result.fun), gap=float(result.mip_gap), nodes=int(result.mip_node_count),
                              flags_ship=int(np.sum(positive & flags_actual)),
                              flags_nonship=int(np.sum(~positive & flags_actual)),
                              cutoff_ship=int(np.sum(positive & accepted)),
                              cutoff_nonship=int(np.sum(~positive & accepted)),
                              l1=float(np.abs(param).sum()))
    return param, stats


def train(data, project, cap=CAP):
    suffix = "_wide" if cap == WIDE_CAP else ""
    supplied, records = [], {}
    for day in EARLY:
        b = open_bank(data, project, day, "train")
        rows, roles, details = labelled(data, project, day, b.calls)
        good = b.valid[rows]
        records[day] = dict(original_roles=np.bincount(roles, minlength=3).tolist(),
                            common_support_roles=np.bincount(roles[good], minlength=3).tolist())
        selected, role = rows[good], roles[good]
        supplied.append((b.variables[selected], b.shuffled[selected], role))
    orig, other, role = list(map(np.concatenate, zip(*supplied)))
    used = role > 0
    mean = orig.mean(axis=0)
    spread = orig.std(axis=0).clip(min=.1)
    baseline = orig[used, 0]
    y = role[used] == 2
    fits, stats = {"mean": mean, "spread": spread}, {}
    for objective in OBJECTIVES:
        for family in DESIGNS:
            key = family + suffix + "_" + objective
            phi = transform(orig, other, mean, spread, family)[used]
            w, stats[key] = optimize(phi, baseline, y, objective, cap=cap)
            if w is not None:
                fits[key] = w
            print(key, stats[key], flush=True)
    scratch = data / HERE.name
    scratch.mkdir(exist_ok=True)
    path = scratch / f"coefficients{suffix}.npz"
    np.savez(path, **fits)
    save(HERE / f"training{suffix}.json", dict(daywise_roles=records, known_ship=int(y.sum()), known_nonship=int((~y).sum()),
        normalization_uses_training_only=True, weak_background_used_only_for_input_scale=True,
        fixed_training_cutoff=ORIGINAL_HIGH, l1_limit=cap, decision_margin=MARGIN, node_limit=NODE_LIMIT,
        time_limit_seconds_per_arm=TIME_LIMIT, seed=SEED, training_proxies_are_not_area_budget=True,
        coefficients_sha256=digest(path), model_parameters_written_to_public_release=False, fits=stats))


def training_manifest():
    return {f"training{suffix}.json": digest(HERE / f"training{suffix}.json") for suffix in ("", "_wide")}


def load_models(data):
    reference = None
    all_fits = {}
    for suffix in ("", "_wide"):
        report = json.loads((HERE / f"training{suffix}.json").read_bytes())
        path = audit.ordinary(data / HERE.name / f"coefficients{suffix}.npz")
        assert digest(path) == report["coefficients_sha256"]
        with np.load(path, allow_pickle=False) as model:
            mean, spread = model["mean"], model["spread"]
            values = {k: model[k] for k in model.files if k not in ("mean", "spread")}
        if reference is None:
            reference = mean, spread
        else:
            np.testing.assert_array_equal(reference[0], mean)
            np.testing.assert_array_equal(reference[1], spread)
        for name, w in values.items():
            family = next(k for k in DESIGNS if name.startswith(k + "_"))
            cap = report["l1_limit"]
            assert np.abs(w).sum() <= cap + 2e-6
            all_fits[name] = family, w, cap
    mean, spread = reference
    return mean, spread, all_fits


def corrections(bank, models):
    mean, spread, weights = models
    scores = {"original": np.zeros(len(bank.calls))}
    for name, (family, w, cap) in weights.items():
        out = np.zeros(len(bank.calls))
        x = transform(bank.variables[bank.valid], bank.shuffled[bank.valid], mean, spread, family)
        out[bank.valid] = x @ w
        assert np.max(np.abs(out)) <= cap + 2e-6
        assert np.all(out[~bank.valid] == 0.)
        scores[name] = out
    return scores


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("--wide", action="store_true")
    a = p.parse_args()
    train(a.data, a.project, WIDE_CAP if a.wide else CAP)
