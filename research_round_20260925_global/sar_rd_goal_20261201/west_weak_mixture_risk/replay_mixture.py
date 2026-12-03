"""Lock weak-mixture risks on July blocks and replay the existing later RD pool."""
import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import torch

from mixture import ASSUMPTIONS, SEEDS, UPDATES, fit_head, scores

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATES = ("20200719", "20200724", "20200824", "20200910")
KNOWN_LOCK = PUBLIC / "west_short_cnn_scene/lock.json"
AMPLITUDE = (0., .25, .50, 1.)
ARMS = ("original", *ASSUMPTIONS)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(base, role, slices, weak, cutoff):
    keep = role != 2
    known = base[keep]
    idx = np.arange(len(base))[keep]
    mid = known.mean(axis=0)
    spread = np.maximum(known.std(axis=0), .1)

    def encode(x):
        return torch.from_numpy(np.clip((x - mid) / spread, -8., 8.).astype("f4"))

    x = encode(known)
    y = torch.from_numpy(role[keep] == 1)
    proxy = [torch.from_numpy((idx >= a) & (idx < b) &
                              (known[:, 0] >= cutoff) & y.numpy()) for a, b in slices]
    unknown = [encode(z) for z in weak]
    assert all(v.any() for v in proxy)
    heads, stats = {}, {}
    for name, pi in ASSUMPTIONS.items():
        values = [fit_head(x, y, proxy, unknown, pi, seed) for seed in SEEDS]
        heads[name] = [h for h, _ in values]
        stats[name] = {"assumed_positive_contamination": pi, "training": [t for _, t in values]}
    receipt = {"feature_count": known.shape[1], "hidden_units": 4, "parameter_count": 109,
               "training_seeds": list(SEEDS), "updates": UPDATES, "learning_rate": .01,
               "weight_decay": .03, "known_ships": int(y.sum()), "known_nonships": int((~y).sum()),
               "known_high_score_ships_by_date": [int(v.sum()) for v in proxy],
               "weak_unmatched_by_date": [len(v) for v in weak], "arms": stats}
    return encode, heads, receipt


def features_before_scoring(project, data, cutoff):
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    paths = sys.path[:]
    loaded = set(sys.modules)
    legacy = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_matched_weak_tail/suppression.py")))
    base, roles, r = legacy.train_rows(data)
    lengths = np.cumsum([0, *[sum(r[d]["retained_roles"].values()) for d in DATES[:2]]])
    libraries = legacy.training_weak_rows(data, above_lock_only=True)
    weak = [libraries[d]["all_far"] for d in DATES[:2]]
    assert [len(v) for v in weak] == [651, 219]
    assert base.shape[1] == 25 and all(np.all(z[:, 0] >= cutoff) for z in weak)
    encode, models, fit_record = fit(base, roles, list(zip(lengths[:-1], lengths[1:])), weak, cutoff)
    dates = {}
    source = data / legacy.model.prior.prior.HERE.name
    assert source.name == "all_reference_identity"
    for day in DATES:
        scopes = ("full",) if day in DATES[:2] else ("full", "sub")
        dates[day] = {}
        with np.load(source / f"{day}_features.npz", allow_pickle=False) as f:
            for scope in scopes:
                calls = legacy.model.original(day, data, scope)
                x = np.column_stack((calls[:, 0], f[scope + "_features"][:, :24])).astype("f4")
                assert len(x) == len(calls) and np.isfinite(x).all()
                q = encode(x)
                dates[day][scope] = calls, {a: scores(q, h) for a, h in models.items()}
    sys.path[:] = paths
    for name in set(sys.modules) - loaded:
        path = getattr(sys.modules[name], "__file__", None)
        if path and any(Path(path).is_relative_to(root) for root in (PUBLIC, project)):
            del sys.modules[name]
    return dates, fit_record


def attach(r, cfar, project, data, bank, days, scope):
    out = {}
    for day in days:
        raw, score = bank[day][scope]
        np.testing.assert_array_equal(raw, r.engine.original(data, day, scope))
        graph, _, _ = cfar.attach(r, data, project, day, scope, (raw, raw, None), day in DATES[:2])
        out[day] = graph, raw, score
    return out


def rank(r, bank, model, width, scales):
    marked = {}
    for d, (graph, raw, z) in bank.items():
        calls = raw.copy()
        if width:
            mid, scale = scales[model]
            calls[:, 0] += width * np.tanh((z[model] - mid) / scale)
        marked[d] = graph.mark(calls)
    return r.engine.rank_inputs(marked)


def lockpoints(r, cfar, early):
    api = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    targets = api.snapshot(rank(r, early, "original", 0., {}), r.CUT, n, area)
    assert [targets["days"][d]["tp"] for d in DATES[:2]] == [22, 49]
    scales = {}
    for a in ASSUMPTIONS:
        v = np.concatenate([z[a][raw[:, 0] >= r.CUT] for _, raw, z in early.values()])
        q1, mid, q3 = np.quantile(v, [.25, .50, .75])
        scales[a] = [float(mid), float(max(q3 - q1, .125))]
    recipes = {}
    for a in ARMS:
        cases = []
        for weight in (0.,) if a == "original" else AMPLITUDE:
            rows = rank(r, early, a, weight, scales)
            high = min(cfar.prefix_metrics({d: rows[d]}, t["tp"])[1] for d,t in targets["days"].items())
            strict = api.summarize(rows, n, area)["area_precision90"]
            cases.append({"width": weight, "high": api.snapshot(rows, high, n, area),
                          "strict": api.snapshot(rows, strict, n, area)})
        recipe = min(cases, key=lambda v: (v["high"]["fp"], v["width"]))
        choice = min((v for v in cases if v["strict"]), key=lambda v:
                     (-v["strict"]["tp"], v["strict"]["fp"], v["width"]), default=None)
        recipes[a] = {"high": {"width": recipe["width"], "pick": recipe["high"]},
                      "strict": None if choice is None else {"width": choice["width"], "pick": choice["strict"]},
                      "trials": cases}
    return scales, recipes


def replay(r, cfar, bank, n, area, scales, recipe):
    api = r.engine.earlier_score
    report = {}
    for a, options in recipe.items():
        prior = {}
        for k in ("high", "strict", "fixed_width"):
            selection = options.get(k) if k != "fixed_width" else {
                "width": 0. if a == "original" else 1., "pick": {"threshold": r.CUT}}
            if selection is None:
                prior[k] = None
                continue
            rows = rank(r, bank, a, selection["width"], scales)
            _, same = cfar.prefix_metrics(rows, ceil(.8*n))
            cuts = api.summarize(rows, n, area)
            prior[k] = {"width": selection["width"],
                        "frozen": api.snapshot(rows, selection["pick"]["threshold"], n, area),
                        "same80": api.snapshot(rows, same, n, area),
                        "strict_area": api.snapshot(rows, cuts["area_precision90"], n, area)}
        report[a] = prior
    return {"area_km2": area, "reference_ships": n, "arms": report}


def run(project, data, out):
    t0 = time.perf_counter()
    old = json.loads(KNOWN_LOCK.read_bytes())["arms"]["original"]["high"]["point"]["threshold"]
    bank, fit_log = features_before_scoring(project, data, old)
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    assert r.CUT == old
    early = attach(r, cfar, project, data, bank, DATES[:2], "full")
    scale, recipe = lockpoints(r, cfar, early)
    lock = out / "lock.json"
    r.engine.save(lock, {"protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"), "fit": fit_log,
                         "scales": scale, "recipe": recipe, "late_refs_read_before_lock": False,
                         "formal_confirmation_scored": False})
    overall = {}
    for scope, (area, n) in r.engine.SCOPES.items():
        later = attach(r, cfar, project, data, bank, DATES[2:], scope)
        x = replay(r, cfar, later, n, area, scale, recipe)
        print(scope, {a: [(u["width"], u["frozen"]["tp"], u["frozen"]["fp"],
                          u["same80"]["fp"] if u["same80"] else None) if u is not None else None
                         for u in q.values()] for a, q in x["arms"].items()}, flush=True)
        overall[scope] = x
    real_baseline = overall["full"]["arms"]["original"]["high"]["frozen"]
    assert (real_baseline["tp"], real_baseline["fp"]) == (136, 631)
    r.engine.save(out / "results.json", {"lock_sha256": digest(lock), "scopes": overall,
                                        "formal_confirmation_scored": False})
    print(f"Elapsed {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.verify:
        with TemporaryDirectory(prefix="verify_rd_weak_mixture_") as t:
            out = Path(t)
            run(a.project, a.data, out)
            names = ("lock.json", "results.json")
            assert all((out / n).read_bytes() == (HERE / n).read_bytes() for n in names)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {n: digest(HERE / n) for n in names},
            "formal_confirmation_scored": False}, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(a.project, a.data, HERE)
