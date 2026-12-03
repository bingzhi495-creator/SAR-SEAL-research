"""Prelocked replay of a center-to-perimeter RD power connectivity feature."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil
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
SOURCE = PUBLIC / "west_short_cnn_scene"
sys.path.insert(0, str(SOURCE))
spec = spec_from_file_location("_power_path_scene", SOURCE / "scene_train.py")
scene = module_from_spec(spec)
spec.loader.exec_module(scene)

ARMS = ("original", "edge_max", "radial_shuffle", "true_path")
scene.ARMS = ARMS
JOIN = np.indices((5, 5)) - 2
PERIMETER = (abs(JOIN).max(axis=0) == 2)
RADIUS_SQUARED = (JOIN**2).sum(axis=0).ravel()


def radius_permutation(seed):
    rng = np.random.default_rng(seed)
    result = np.arange(25)
    for radius in np.unique(RADIUS_SQUARED):
        side = np.flatnonzero(RADIUS_SQUARED == radius)
        result[side] = rng.permutation(side)
    return result


PERMUTATIONS = tuple(radius_permutation(seed) for seed in (271, 619, 857))


def saddle_prominence(z):
    """Highest bottleneck of any four-connected path from the center to the perimeter."""
    reach = np.full(z.shape, -np.inf, dtype=float)
    reach[..., 2, 2] = z[..., 2, 2]
    for _ in range(24):
        nxt = reach.copy()
        np.maximum(nxt[..., :-1, :], np.minimum(reach[..., 1:, :], z[..., :-1, :]), out=nxt[..., :-1, :])
        np.maximum(nxt[..., 1:, :], np.minimum(reach[..., :-1, :], z[..., 1:, :]), out=nxt[..., 1:, :])
        np.maximum(nxt[..., :, :-1], np.minimum(reach[..., :, 1:], z[..., :, :-1]), out=nxt[..., :, :-1])
        np.maximum(nxt[..., :, 1:], np.minimum(reach[..., :, :-1], z[..., :, 1:]), out=nxt[..., :, 1:])
        reach = nxt
    return z[..., 2, 2] - reach[..., PERIMETER].max(axis=-1)


def design(calls, measured):
    original = calls[:, :1]
    center = measured[..., 2, 2]
    max_edge = measured[..., PERIMETER].max(axis=-1)
    ring_control = center - np.minimum(center, max_edge)
    flat = measured.reshape(-1, 2, 25)
    shuffle = np.mean([saddle_prominence(flat[..., pr].reshape(-1, 2, 5, 5))
                       for pr in PERMUTATIONS], axis=0)
    return tuple(np.column_stack((original, x)) for x in (ring_control, shuffle, saddle_prominence(measured)))


def cache(data, day, scope):
    p = data / "rd_masked_patch_rank" / f"{day}_patches.npz"
    with np.load(p, allow_pickle=False) as bank:
        calls, x, masks = tuple(bank[f"{scope}_{key}"] for key in ("calls", "patches", "mask"))
    assert masks.shape == (len(calls), 5, 5) and x.shape == (len(calls), 2, 5, 5)
    ready = masks.all(axis=(1, 2))
    assert np.isfinite(x[ready]).all()
    return calls, x, ready


def fit(r, project, data):
    groups = []
    summary = {}
    for day in scene.DATES[:2]:
        calls, patches, ready = cache(data, day, "train")
        cal = r.engine.original(data, day, "full")
        assert not (set(map(tuple, calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
        selected, roles, _ = r.engine.labelled(data, project, day, calls)
        valid = (roles > 0) & ready[selected]
        rows = selected[valid]
        y = roles[valid] == 2
        inputs = design(calls[rows], patches[rows])
        groups.append((y, inputs))
        summary[day] = {"ship": int(y.sum()), "explicit_nonship": int((~y).sum()), "calibration_center_overlap": 0}
    target = np.concatenate([y for y, items in groups])
    estimates = []
    for index in range(len(ARMS) - 1):
        x = np.concatenate([items[index] for _, items in groups])
        scale = StandardScaler().fit(x)
        lr = LogisticRegression(C=1., class_weight="balanced", random_state=0, max_iter=300)
        lr.fit(scale.transform(x), target)
        estimates.append((scale, lr))
    return estimates, summary


def frames(r, cfar, project, data, day, models):
    calls, x, ready = cache(data, day, "full")
    np.testing.assert_array_equal(calls, r.engine.original(data, day, "full"))
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in scene.DATES[:2])
    evidence = np.full((len(calls), len(models)), np.nan)
    for j, ((scale, lr), values) in enumerate(zip(models, design(calls[ready], x[ready]), strict=True)):
        evidence[ready, j] = lr.decision_function(scale.transform(values))
    return graph, calls, evidence


def known_at_high(r, late):
    out = {}
    for day, (graph, calls, evidence) in late.items():
        high = calls[calls[:, 0] >= r.CUT]
        known = [(role == "tp", *np.r_[calls[index, 0], evidence[index]])
                 for _, role, _, index in graph.mark(high)
                 if role in ("tp", "explicit_nonship") and np.isfinite(evidence[index]).all()]
        y, *columns = np.asarray(known, dtype=float).T
        out[day] = {"ship": int(y.sum()), "explicit_nonship": int(np.sum(y == 0)),
                    "auc": {name: float(roc_auc_score(y, x)) for name, x in zip(ARMS, columns, strict=True)},
                    "high": len(high), "high_with_full_support": int(np.isfinite(
                        evidence[calls[:, 0] >= r.CUT, 0]).sum())}
    return out


def run(project, data, out):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    models, record = fit(r, project, data)
    early = {d: frames(r, cfar, project, data, d, models) for d in scene.DATES[:2]}
    lock = scene.freeze(r, cfar, early)
    lock.update(training=record, protocol_sha256=scene.digest(HERE / "PROTOCOL_ZH.md"))
    lock_file = out / "lock.json"
    r.engine.save(lock_file, lock)
    print("Early lock", scene.digest(lock_file), record, flush=True)
    late = {d: frames(r, cfar, project, data, d, models) for d in scene.DATES[2:]}
    api = r.engine.earlier_score
    area, n = r.engine.SCOPES["full"]
    report = {}
    for arm, frozen in lock["arms"].items():
        report[arm] = {}
        for tag, rule in (*frozen.items(), ("fixed_half", {"weight": .5 if arm != "original" else 0,
                                                         "point": {"threshold": r.CUT}})):
            if tag == "trials" or rule is None:
                continue
            rows = scene.rank(r, late, arm, rule["weight"], lock["scale"])
            _, at_80 = cfar.prefix_metrics(rows, ceil(.8*n))
            exact = api.summarize(rows, n, area)
            report[arm][tag] = {
                "weight": rule["weight"],
                "locked_point": api.snapshot(rows, rule["point"]["threshold"], n, area),
                "same132": api.snapshot(rows, at_80, n, area),
                "budget": api.snapshot(rows, exact["area"], n, area),
                "budget_precision90": api.snapshot(rows, exact["area_precision90"], n, area),
            }
    assert report["original"]["high"]["same132"]["fp"] == 370
    r.engine.save(out / "results.json", {
        "arms": report, "known_at_high": known_at_high(r, late),
        "lock_sha256": scene.digest(lock_file), "formal_confirmation_scored": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        names = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_west_power_path_") as root:
            destination = Path(root)
            run(args.project, args.data, destination)
            assert all((destination / name).read_bytes() == (HERE / name).read_bytes() for name in names)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {name: scene.digest(HERE / name) for name in names}
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
