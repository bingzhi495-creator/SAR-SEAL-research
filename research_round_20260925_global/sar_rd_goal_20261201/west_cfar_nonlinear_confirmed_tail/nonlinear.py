"""Earlier-only nonmonotone scoring from matched old classical West RD observations."""

import argparse
from hashlib import sha256
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_joshi_rd_cfar_baseline"))
import cfar

METHODS = ("original", "os", "joshi_k", "linear_pair", "quadratic_pair", "quadratic_tail", "scrambled_tail")
Q_LEVELS = np.array([0., .05, .10, .25, .5, .75, .9, .95, 1.])
WIDTHS = (0., .25, .5, 1.)
STEPS, LR, TAU, PENALTY = 240, .025, .2, .05
SCRAMBLE_SEED = 56093
TRIU = np.triu_indices(6)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def feature_input(high, values):
    x = np.column_stack((high[:, 0], values))
    x[:, 3:] = np.log1p(x[:, 3:])
    return x


def mismatch(day, x):
    """Rotate rows with equal raw-score bins; only nonraw initial inputs move."""
    bins = np.floor(x[:, 0] / .5).astype(int)
    donor = np.arange(len(x))
    for group in np.unique(bins):
        ix = np.flatnonzero(bins == group)
        ordering = np.random.default_rng(np.random.SeedSequence([int(day), SCRAMBLE_SEED,
                                                                 int(group) % 2**32])).permutation(ix)
        donor[ordering] = np.roll(ordering, 1)
    shuffled = x.copy()
    shuffled[:, 1:] = x[donor, 1:]
    return shuffled, int(np.sum(donor != np.arange(len(x))))


def robust(v):
    q1, mid, q3 = np.quantile(v, [.25, .5, .75], axis=0)
    return mid, np.maximum(q3 - q1, .10)


def expansion(z):
    return z[:, TRIU[0]] * z[:, TRIU[1]]


def fit_scale(x):
    mean, spread = robust(x)
    z = ((x - mean) / spread).clip(-4., 4.)
    midpoint, width = robust(expansion(z))
    return mean, spread, midpoint, width


def design(x, scales, *, linear):
    center, size, polycenter, polysize = scales
    z = ((x - center) / size).clip(-4., 4.)
    if linear:
        return z
    return np.column_stack((z, ((expansion(z) - polycenter) / polysize).clip(-4., 4.)))


def empirical_map(model, raw):
    qx, qy = np.quantile(model, Q_LEVELS), np.quantile(raw, Q_LEVELS)
    uniq, inv = np.unique(qx, return_inverse=True)
    mapped = np.bincount(inv, weights=qy) / np.bincount(inv)
    assert len(uniq) >= 2
    return uniq, mapped


def remap(score, points):
    x, y = points
    mapped = np.interp(score, x, y)
    for i, delta in ((0, np.minimum(score - x[0], 0.)), (-1, np.maximum(score - x[-1], 0.))):
        j = 1 if i == 0 else -2
        rate = (y[i] - y[j]) / (x[i] - x[j])
        mapped += rate * delta
    return mapped


def pair_risk(error_per_nonship, tail):
    average = error_per_nonship.mean()
    if not tail:
        return average
    smooth_max = TAU * (torch.logsumexp(error_per_nonship / TAU, dim=0)
                        - np.log(len(error_per_nonship)))
    return .5 * (average + smooth_max)


def fit_weights(rows, known, tail):
    x = torch.as_tensor(rows, dtype=torch.float64)
    weight = torch.zeros(rows.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([weight], lr=LR)
    positives, negatives = x[known == 2], x[known == 1]
    if min(len(positives), len(negatives)) < 8:
        raise ValueError("too few verified fit labels on exactly common support")

    def loss_terms():
        p, n = positives @ weight, negatives @ weight
        costs = F.softplus(n[:, None] - p[None, :]).mean(dim=1)
        risk = pair_risk(costs, tail) + PENALTY * weight.square().mean()
        return risk, costs

    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        risk, _ = loss_terms()
        risk.backward()
        opt.step()
    with torch.no_grad():
        risk, costs = loss_terms()
        weights = weight.numpy().copy()
        return weights, dict(mean_pair_loss=float(costs.mean()), max_negative_pair_loss=float(costs.max()),
                             penalized_loss=float(risk), weight_l2=float(np.linalg.norm(weights)),
                             parameter_count=len(weights))


def known_pool(r, data, project, day):
    from student import read_rd

    path = r.engine.audit.ordinary(data / "rd_local_scale_rank" / f"{day}_features.npz")
    with np.load(path, allow_pickle=False) as bank:
        all_train = bank["train_calls"]
    expected, _ = read_rd(data, day, "train")
    np.testing.assert_array_equal(all_train, expected)
    cal = r.engine.original(data, day, "full")
    set_fit = set(map(tuple, all_train[:, 1:]))
    assert not set_fit.intersection(map(tuple, cal[:, 1:]))
    index, roles, _ = r.engine.labelled(data, project, day, all_train)
    labels = np.zeros(len(all_train), dtype=np.int8)
    labels[index] = roles
    use = all_train[:, 0] >= r.CUT
    measured, receipt = cfar.measure(r, data, day, {"fit": all_train[use]})
    values = measured["fit"]
    common = np.isfinite(values).all(axis=1)
    x = feature_input(all_train[use][common], values[common])
    y = labels[use][common]
    return x, y, dict(train_scene_calls=len(all_train), train_high_calls=int(use.sum()),
                       train_supported=int(common.sum()), train_known_ships=int(np.sum(y == 2)),
                       train_known_nonships=int(np.sum(y == 1)), other_supports=int(np.sum(y == 0)),
                       coordinates_overlapping_calibration=0, raw_call_bank_equality=True,
                       recording=receipt)


def fit(r, data, project):
    day = r.wind["EARLY"][1]
    x, y, training = known_pool(r, data, project, day)
    wrong, swaps = mismatch(day, x)
    scale = fit_scale(x)
    known = y > 0
    weights, mappings, fits = {}, {}, {}
    training["swapped_input_rows"] = swaps
    mappings["os"] = empirical_map(x[:, 2], x[:, 0])
    mappings["joshi_k"] = empirical_map(x[:, 4], x[:, 0])
    for name in METHODS[3:]:
        used = wrong if name == "scrambled_tail" else x
        z = design(used, scale, linear=name == "linear_pair")
        weights[name], fits[name] = fit_weights(z[known], y[known], tail=name.endswith("_tail"))
        mappings[name] = empirical_map(z @ weights[name], x[:, 0])
    training["objective_checks"] = fits
    training["score_axis_count"] = x.shape[1]
    training["training_weight_sha256"] = {
        name: sha256(used.tobytes()).hexdigest() for name, used in weights.items()}
    return scale, weights, mappings, training


def score_views(r, data, day, scopes, fit_parameters):
    scale, weights, maps = fit_parameters
    packs, receipt = cfar.prepare(r, data, day, scopes)
    points = np.vstack([fields[1][:, 1:] for fields in packs.values()]).astype(int)
    unique, row, inv = np.unique(points, axis=0, return_index=True, return_inverse=True)
    base = np.vstack([fields[1] for fields in packs.values()])
    cls = np.vstack([fields[2] for fields in packs.values()])
    np.testing.assert_array_equal(unique[inv], base[:, 1:])
    np.testing.assert_allclose(cls[row][inv], cls, atol=0, rtol=0, equal_nan=True)
    present = np.isfinite(cls[row]).all(axis=1)
    joined = np.full((len(row), len(METHODS) - 1), np.nan)
    remapped = joined.copy()
    original = base[row][present]
    receipt["mismatched_rows"] = 0
    if len(original):
        x = feature_input(original, cls[row][present])
        wrong, count = mismatch(day, x)
        receipt["mismatched_rows"] = count
        for j, method in enumerate(METHODS[1:]):
            if method in ("os", "joshi_k"):
                raw = cls[row][present, cfar.ARMS.index(method)]
                mapped = x[:, 2 if method == "os" else 4]
            else:
                used = wrong if method == "scrambled_tail" else x
                raw = design(used, scale, linear=method == "linear_pair") @ weights[method]
                mapped = raw
            joined[present, j] = raw
            remapped[present, j] = remap(mapped, maps[method])
    result = {}
    start = 0
    for scope, (all_calls, high, _) in packs.items():
        p = inv[start:start + len(high)]
        result[scope] = all_calls, high, joined[p], remapped[p]
        start += len(high)
    return result, receipt


def attach(r, data, project, day, scope, values, early):
    graph, high, _ = cfar.attach(r, data, project, day, scope, values[:3], early)
    return graph, high, values[2], values[3]


def rank(r, frames, method, *, mode, gate=None, width=1.):
    marked = {}
    for day, (graph, high, conditional, mapped) in frames.items():
        good = np.isfinite(conditional).all(axis=1)
        if method == "original":
            marked[day] = graph.mark(high[good] if mode == "conditional" else high)
            continue
        j = METHODS.index(method) - 1
        if mode == "conditional":
            rows = high[good].copy()
            rows[:, 0] = conditional[good, j]
        elif mode == "veto":
            rows = high if gate is None else high[~good | (conditional[:, j] >= gate)]
        elif mode == "remap":
            rows = high.copy()
            rows[good, 0] += width * (mapped[good, j] - rows[good, 0])
            np.testing.assert_array_equal(rows[~good], high[~good])
        else:
            raise ValueError("unregistered ranking mode")
        marked[day] = graph.mark(rows)
    return r.engine.rank_inputs(marked)


def match_at(r, ranked, n, area, target):
    _, cut = cfar.prefix_metrics(ranked, target)
    return r.engine.earlier_score.snapshot(ranked, cut, n, area)


def day_cut(ranked, targets):
    cuts = [cfar.prefix_metrics({day: ranked[day]}, hits)[1] for day, hits in targets.items()]
    return None if any(x is None for x in cuts) else min(cuts)


def high_threshold(r, marked, n, area, target):
    cut = day_cut(marked, target)
    return r.engine.earlier_score.snapshot(marked, cut, n, area)


def build_lock(r, cases, training, receipts):
    s = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    original = rank(r, cases, "original", mode="remap")
    before = s.snapshot(original, r.CUT, n, area)
    target = {d: v["tp"] for d, v in before["days"].items()}
    assert target == {"20200719": 22, "20200724": 49}
    common = s.snapshot(rank(r, cases, "original", mode="conditional"), r.CUT, n, area)
    assert common["tp"] == 45
    arms = {}
    for method in METHODS:
        cond = rank(r, cases, method, mode="conditional")
        best = match_at(r, cond, n, area, ceil(.8 * common["tp"]))
        strict = s.snapshot(cond, s.summarize(cond, n, area)["area_precision90"], n, area)
        veto = dict(cut=None, point=before)
        if method != "original":
            j = METHODS.index(method) - 1
            candidates = np.concatenate([z[:, j][np.isfinite(z[:, j])] for _, _, z, _ in cases.values()])
            for gate in np.unique(np.quantile(candidates, np.linspace(0., 1., 21))):
                cut = rank(r, cases, method, mode="veto", gate=gate)
                point = s.snapshot(cut, r.CUT, n, area)
                keep = all(point["days"][d].get("tp", 0) >= t for d, t in target.items())
                if keep and point["fp"] < veto["point"]["fp"]:
                    veto = dict(cut=float(gate), point=point)
        tradeoffs = []
        for width in WIDTHS if method != "original" else (0.,):
            marked = rank(r, cases, method, mode="remap", width=width)
            hp = high_threshold(r, marked, n, area, target) if method != "original" else before
            sp = s.snapshot(marked, s.summarize(marked, n, area)["area_precision90"], n, area)
            tradeoffs.append(dict(width=width, high=hp, strict=sp))
        high_plan = min([p for p in tradeoffs if p["high"]],
                        key=lambda p: (p["high"]["fp"], p["width"]))
        strict_candidates = [p for p in tradeoffs if p["strict"]]
        strict_plan = min(strict_candidates, key=lambda p: (-p["strict"]["tp"], p["strict"]["fp"], p["width"]),
                          default=None)
        arms[method] = dict(conditional_high=best, conditional_strict=strict,
                            veto=veto, remap_high=high_plan, remap_strict=strict_plan)
    return dict(protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"), source_sha256=digest(Path(__file__)),
                training=training, early_measurements=receipts, cfar_source_sha256=digest(Path(cfar.__file__)),
                early_common_reachable=common["tp"], early_common_required=ceil(.8 * common["tp"]),
                late_references_read_before_freeze=False, per_day_required=target, arms=arms)


def evaluate_scope(r, frames, lock, n, area):
    s = r.engine.earlier_score
    anc = rank(r, frames, "original", mode="conditional")
    avail = s.snapshot(anc, s.summarize(anc, n, area)["all"], n, area)["tp"]
    result = {}
    for name, fixed in lock["arms"].items():
        cond = rank(r, frames, name, mode="conditional")
        gate = rank(r, frames, name, mode="veto", gate=fixed["veto"]["cut"])
        high = rank(r, frames, name, mode="remap", width=fixed["remap_high"]["width"])
        all_remap = rank(r, frames, name, mode="remap", width=1.)
        plan = fixed["remap_strict"]
        learned_strict = rank(r, frames, name, mode="remap", width=plan["width"]) if plan else {}
        raw_cuts = s.summarize(cond, n, area)
        whole_cuts = s.summarize(all_remap, n, area)
        result[name] = dict(
            condition_ap=cfar.prefix_metrics(cond, 1)[0],
            condition_july=s.snapshot(cond, fixed["conditional_high"]["threshold"], n, area),
            condition_same80=match_at(r, cond, n, area, ceil(.8 * avail)),
            condition_same100=match_at(r, cond, n, area, 100),
            condition_low_area=s.snapshot(cond, raw_cuts["area"], n, area),
            whole_veto=s.snapshot(gate, r.CUT, n, area),
            whole_remap_high=s.snapshot(high, fixed["remap_high"]["high"]["threshold"], n, area),
            whole_remap_strict=s.snapshot(learned_strict, plan["strict"]["threshold"], n, area) if plan else None,
            whole_remap_fixed1_same80=match_at(r, all_remap, n, area, ceil(.8 * n)),
            whole_remap_fixed1_low_area=s.snapshot(all_remap, whole_cuts["area"], n, area),
        )
    return dict(common_covered_ships=avail, common_covered_per_date={
        day: int(np.isfinite(x).all(axis=1).sum()) for day, (_, _, x, _) in frames.items()},
        area_km2=area, scene_ships=n, results=result)


def execute(data, project, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    scales, fits, maps, note = fit(r, data, project)
    early, receipts = {}, {}
    for day in r.wind["EARLY"]:
        pack, receipts[day] = score_views(r, data, day, ("full",), (scales, fits, maps))
        early[day] = attach(r, data, project, day, "full", pack["full"], True)
    lock = build_lock(r, early, note, receipts)
    r.engine.save(out / "lock.json", lock)
    h = digest(out / "lock.json")
    print("July lock", h, note, flush=True)
    late = {d: score_views(r, data, d, tuple(r.engine.SCOPES), (scales, fits, maps)) for d in r.wind["LATE"]}
    results = {}
    for scope, (area, n) in r.engine.SCOPES.items():
        cases = {d: attach(r, data, project, d, scope, p[0][scope], False) for d, p in late.items()}
        results[scope] = evaluate_scope(r, cases, lock, n, area)
        print("Measured", scope, results[scope]["common_covered_per_date"], flush=True)
    assert digest(out / "lock.json") == h
    baseline = results["full"]["results"]["original"]["whole_veto"]
    assert (baseline["tp"], baseline["fp"]) == (136, 631)
    r.engine.save(out / "results.json", {"lock_sha256": h, "measurement": {d: x[1] for d, x in late.items()},
        "whole_parameters_selected_early": True, "per_candidate_scores_saved": False,
        "formal_confirmation_scored": False, "scopes": results})
    return r


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    sys.path[:0] = [str(args.project / p) for p in ("tools_local", "power_rd_projection", "")]
    if args.verify:
        with TemporaryDirectory(prefix="west_nonlinear_tail_verify_") as p:
            folder = Path(p)
            r = execute(args.data, args.project, folder)
            names = ("lock.json", "results.json")
            assert all((HERE / name).read_bytes() == (folder / name).read_bytes() for name in names)
            r.engine.save(HERE / "verification.json", {"byte_exact": True, "sha256": {k: digest(folder / k) for k in names}})
    else:
        assert not (HERE / "lock.json").exists()
        execute(args.data, args.project, HERE)


if __name__ == "__main__":
    main()
