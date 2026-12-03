"""Compare fixed contemporary exposures on measurable West high-resolution RD candidates."""
import argparse
from collections import defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from vh_reader import DATES, measure

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
model_api = runpy.run_path(str(PUBLIC / "native_rd_parent_teacher/models.py"))
CompactCNN = model_api["CompactCNN"]
balanced_batches = model_api["balanced_batches"]
predict = model_api["predict"]

ARMS = ("original", "guard3", "cnn_180", "cnn_100", "cnn_100_lower", "cnn_300_lower")
WEIGHTS = (0.0, 0.25, 0.5, 1.0)
BATCH = 24
SEEDS = (11, 29, 47)
COSINE_ARM = "cnn_300_cosine"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def eligible(windows):
    return np.isfinite(windows[:, 0, 0])


def guard3(windows):
    power = 10 ** (2.4 * windows.astype(np.float64))
    smooth = uniform_filter1d(power, 3, axis=1, mode="wrap")
    smooth = uniform_filter1d(smooth, 3, axis=2, mode="nearest")
    distance = np.abs(np.arange(-8, 9))
    center = smooth[:, :, distance <= 4].max(axis=(1, 2))
    background = np.quantile(power[:, :, distance >= 6], .75, axis=(1, 2))
    return 10 * np.log10(center / background)


def balanced_loss(target, logits):
    cases = np.logaddexp(0.0, logits) - target * logits
    return float(.5 * (cases[target == 0].mean() + cases[target == 1].mean()))


def fit(r, project, data, *, cosine=False, loop_seconds=None):
    day = DATES[1]
    bank = r.engine.open_bank(data, project, day, "train")
    cal = r.engine.original(data, day, "full")
    assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
    i, roles, _ = r.engine.labelled(data, project, day, bank.calls)
    known = roles > 0
    target = (roles[known] == 2).astype(int)
    points = bank.calls[i[known], 1:].astype(int)
    rd = measure(r, project, data, day, points)
    ok = eligible(rd)
    y, x = target[ok], torch.from_numpy(rd[ok, None])
    labels = torch.as_tensor(y, dtype=torch.float32)
    e100, e300 = (ceil(k * len(y) / BATCH) for k in (100, 300))
    schedules = [
        (.002, {180: "cnn_180", e100: "cnn_100"}, False),
        (.0005, {e100: "cnn_100_lower", e300: "cnn_300_lower"}, False),
    ]
    if cosine:
        schedules.append((.0005, {e300: COSINE_ARM}, True))
    assert 180 < e100 < e300
    models = defaultdict(list)
    receipt = {
        "known_candidates_before_window_check": [int(target.sum()), int((target == 0).sum())],
        "ships": int(y.sum()), "explicit_nonships": int((y == 0).sum()),
        "date": day, "train_and_calibration_candidate_overlap": 0,
        "window": [64, 17], "batch_size": BATCH, "seeds": list(SEEDS), "arms": {},
    }
    for seed in SEEDS:
        batches = balanced_batches(y, seed, e300, BATCH)
        for lr, steps, anneal in schedules:
            torch.manual_seed(seed)
            model = CompactCNN()
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
            end = max(steps)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=end - 1, eta_min=lr * .01,
            ) if anneal else None
            start = time.perf_counter()
            for step, batch in enumerate(batches[:end], start=1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x[batch]), labels[batch])
                loss.backward()
                optimizer.step()
                if scheduler is not None and step < end:
                    scheduler.step()
                if step in steps:
                    arm = steps[step]
                    checkpoint = CompactCNN()
                    checkpoint.load_state_dict(model.state_dict())
                    checkpoint.eval()
                    models[arm].append(checkpoint)
                    record = receipt["arms"].setdefault(arm, {
                        "lr": lr, "updates": step, "sample_slots": step * BATCH,
                        "exposure_per_fit_sample": step * BATCH / len(y), "balanced_fit_loss": [],
                    })
                    record["balanced_fit_loss"].append(balanced_loss(y, predict(checkpoint, x)))
                    if anneal:
                        record["schedule"] = "cosine"
                        record["last_update_lr"] = optimizer.param_groups[0]["lr"]
            if loop_seconds is not None:
                loop_seconds.setdefault(steps[end], []).append(time.perf_counter() - start)
    return models, receipt


def features(windows, models):
    supported = eligible(windows)
    result = np.full((len(windows), len(ARMS) - 1), np.nan)
    x = torch.from_numpy(windows[supported, None])
    result[supported, 0] = guard3(windows[supported])
    for j, arm in enumerate(ARMS[2:], start=1):
        result[supported, j] = np.mean([predict(model, x) for model in models[arm]], axis=0)
    return result


def make_frames(r, cfar, project, data, day, scopes, models):
    by_scope = {s: r.engine.original(data, day, s) for s in scopes}
    points, inv = np.unique(np.vstack([x[:, 1:] for x in by_scope.values()]).astype(int),
                            axis=0, return_inverse=True)
    scores = features(measure(r, project, data, day, points), models)
    frames = {}
    start = 0
    for scope, calls in by_scope.items():
        rows = inv[start:start + len(calls)]
        np.testing.assert_array_equal(calls[:, 1:], points[rows])
        graph, _, _ = cfar.attach(r, data, project, day, scope, (calls, calls, None), day in DATES[:2])
        frames[scope] = (graph, calls, scores[rows])
        start += len(calls)
    print(day, len(points), int(np.isfinite(scores[:, 0]).sum()), flush=True)
    return frames


def rank(r, frames, arm, weight, scale):
    rows = {}
    for date, (graph, original, evidence) in frames.items():
        calls = original.copy()
        if arm != "original":
            j = ARMS.index(arm) - 1
            z = evidence[:, j]
            ready = np.isfinite(z)
            calls[ready, 0] += weight * np.tanh((z[ready] - scale[0][j]) / scale[1][j])
        rows[date] = graph.mark(calls)
    return r.engine.rank_inputs(rows)


def freeze(r, cfar, frames):
    api = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    e = np.vstack([z[calls[:, 0] >= r.CUT] for _, calls, z in frames.values()])
    q1, mid, q3 = np.quantile(e[np.isfinite(e).all(axis=1)], [.25, .5, .75], axis=0)
    scale = [mid.tolist(), np.maximum(q3 - q1, .125).tolist()]
    base = api.snapshot(rank(r, frames, "original", 0, scale), r.CUT, n, area)
    assert [base["days"][d]["tp"] for d in DATES[:2]] == [22, 49]
    plans = {}
    for arm in ARMS:
        options = []
        for w in WEIGHTS if arm != "original" else (0.0,):
            rows = rank(r, frames, arm, w, scale)
            hi = min(cfar.prefix_metrics({d: rows[d]}, v["tp"])[1] for d, v in base["days"].items())
            strict = api.summarize(rows, n, area)["area_precision90"]
            options.append({"weight": w, "high": api.snapshot(rows, hi, n, area),
                            "strict": api.snapshot(rows, strict, n, area)})
        high = min(options, key=lambda x: (x["high"]["fp"], x["weight"]))
        strict = min((x for x in options if x["strict"] is not None),
                     key=lambda x: (-x["strict"]["tp"], x["strict"]["fp"], x["weight"]), default=None)
        plans[arm] = {
            "high": {"weight": high["weight"], "point": high["high"]},
            "strict": None if strict is None else {"weight": strict["weight"], "point": strict["strict"]},
            "trials": options,
        }
    return dict(scale=scale, arms=plans, original_early=base)


def known_scores(r, cfar, data, scope, frames):
    groups = {"all_supported": [], "short_only": []}
    for day, (graph, calls, scores) in frames.items():
        high = calls[calls[:, 0] >= r.CUT]
        old, _ = cfar.measure(r, data, day, {scope: high})
        for proposal, legacy, (_, role, _, i) in zip(high, old[scope], graph.mark(high), strict=True):
            np.testing.assert_array_equal(proposal[1:], calls[i, 1:])
            if role in ("tp", "explicit_nonship") and np.isfinite(scores[i]).all():
                row = (role == "tp", *np.r_[calls[i, 0], scores[i]])
                groups["all_supported"].append(row)
                if not np.isfinite(legacy).all():
                    groups["short_only"].append(row)
    result = {}
    for arm, cases in groups.items():
        y, *columns = np.asarray(cases, dtype=float).T
        result[arm] = {
            "ships": int(y.sum()), "explicit_nonships": int((y == 0).sum()),
            "auc": {label: float(roc_auc_score(y, z)) for label, z in zip(ARMS, columns, strict=True)},
        }
    return result


def replay(r, cfar, data, scope, frames, n, area, lock):
    api = r.engine.earlier_score
    scale = lock["scale"]
    original = api.snapshot(rank(r, frames, "original", 0, scale), r.CUT, n, area)
    out = {}
    for arm, rules in lock["arms"].items():
        out[arm] = {}
        for setting in ("high", "strict"):
            rule = rules[setting]
            if rule is None:
                out[arm][setting] = None
                continue
            rows = rank(r, frames, arm, rule["weight"], scale)
            cuts = api.summarize(rows, n, area)
            _, same = cfar.prefix_metrics(rows, ceil(.8*n))
            out[arm][setting] = {
                "weight": rule["weight"],
                "frozen": api.snapshot(rows, rule["point"]["threshold"], n, area),
                "hindsight_same80": api.snapshot(rows, same, n, area),
                "hindsight_area": api.snapshot(rows, cuts["area"], n, area),
                "hindsight_area_precision90": api.snapshot(rows, cuts["area_precision90"], n, area),
            }
    return dict(original_nominal=original, reference_ships=n, area_km2=area, arms=out,
                known_at_high=known_scores(r, cfar, data, scope, frames),
                support={day: {"candidates": len(a), "measured": int(np.isfinite(z[:, 0]).sum())}
                         for day, (_, a, z) in frames.items()})


def run(project, data, out):
    t = time.perf_counter()
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    assert tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) == DATES
    models, fit_log = fit(r, project, data)
    print("Training complete", fit_log, flush=True)
    early = {d: make_frames(r, cfar, project, data, d, ("full",), models)["full"] for d in DATES[:2]}
    lock = freeze(r, cfar, early)
    lock.update(fit=fit_log, protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                late_read_before_lock=False, weights_written=False, formal_confirmation_scored=False)
    path = out / "lock.json"
    r.engine.save(path, lock)
    print("July locked", digest(path), flush=True)
    late = {d: make_frames(r, cfar, project, data, d, tuple(r.engine.SCOPES), models) for d in DATES[2:]}
    result = {scope: replay(r, cfar, data, scope, {d: x[scope] for d, x in late.items()}, n, area, lock)
              for scope, (area, n) in r.engine.SCOPES.items()}
    full = result["full"]
    baseline = full["original_nominal"]
    assert (baseline["tp"], baseline["fp"]) == (136, 631)
    short = full["known_at_high"]["short_only"]
    assert (short["ships"], short["explicit_nonships"]) == (21, 15)
    r.engine.save(out / "results.json", dict(scopes=result, lock_sha256=digest(path),
                                              formal_confirmation_scored=False))
    print(f"Finished in {time.perf_counter() - t:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.verify:
        with TemporaryDirectory(prefix="verify_west_short_cnn_") as root:
            out = Path(root)
            run(args.project, args.data, out)
            names = ("lock.json", "results.json")
            assert all((out / n).read_bytes() == (HERE / n).read_bytes() for n in names)
        import json
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {n: digest(HERE / n) for n in names},
            "formal_confirmation_scored": False,
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
