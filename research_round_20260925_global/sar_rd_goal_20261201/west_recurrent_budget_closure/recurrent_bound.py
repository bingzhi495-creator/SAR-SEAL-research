"""Exact recurring-false-alarm repair bound with the published RD score bank."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import floor
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PAIR_DIR = PUBLIC / "west_recurring_nonship_removal"
BASE_DIR = PUBLIC / "west_budget_score_closure"
PARENT = PUBLIC / "west_short_cnn_scene"
FAMILY = {
    "legacy_guard_and_cnn": ((0, 1, 2, 3, 4, 5, 6, 7, 8), False),
    "legacy_guard_cnn_by_date": ((0, 1, 2, 3, 4, 5, 6, 7, 8), True),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def removed_pairs(data, project):
    loaded = set(sys.modules)
    old_paths = sys.path[:]
    try:
        module = SimpleNamespace(**runpy.run_path(str(PAIR_DIR / "removal.py")))
        frames, _ = module.original_inputs(data, project)
        picks = module.paired_nonship_rows(frames)
        return {arm: {day: set(map(tuple, frames[day].candidates[rows, 1:]))
                      for day, rows in dates.items()} for arm, dates in picks.items()}
    finally:
        sys.path[:] = old_paths
        for name in set(sys.modules) - loaded:
            candidate = getattr(sys.modules[name], "__file__", None)
            if candidate and any(Path(candidate).is_relative_to(root) for root in (PUBLIC, project)):
                del sys.modules[name]


def evaluate_scope(engine, frames, r, cfar, data, scope, budget, removals, earlier):
    scores, roles, days, edges = engine.detect_roles(r, frames, scope, cfar, data,
                                                       only_high=False, include_legacy=True)
    original = engine.evaluate(scores, roles, days, edges, budget, FAMILY, high_gate=r.CUT)
    assert original["geometry_only_max_match"] == earlier["geometry_only_max_match"]
    for arm in FAMILY:
        assert original["families"][arm] == earlier["families"][arm]
    records = {"original": original}
    for scheme, day_map in removals.items():
        changed = np.array([tuple(pair) in day_map[day] for day, (_, p, _) in frames.items()
                            for pair in p[:, 1:]], dtype=bool)
        support = {day: sum(tuple(pair) in day_map[day] for pair in p[:, 1:])
                   for day, (_, p, _) in frames.items()}
        assert not changed.any() or np.all(roles[changed] == "explicit_nonship")
        keep = ~changed
        chosen_dates = [d for d, use in zip(days, keep, strict=True) if use]
        value = engine.evaluate(scores[keep], roles[keep], chosen_dates, edges[keep],
                                budget, FAMILY, high_gate=r.CUT)
        assert value["geometry_only_max_match"] == original["geometry_only_max_match"]
        records[scheme] = dict(value, removed_by_date=support, removed_role_counts=dict(Counter(roles[changed])))
    return records


def run(project, data, output):
    old = sys.path[:]
    sys.path.insert(0, str(BASE_DIR))
    engine = SimpleNamespace(**runpy.run_path(str(BASE_DIR / "replay.py")))
    sys.path[:] = old
    r, cfar, short = engine.registered_code(project)
    model, fit = short.fit(r, project, data)
    assert fit == json.loads((PARENT / "lock.json").read_bytes())["fit"]
    old_proof = BASE_DIR / "joint_coverage.json"
    previous = json.loads(old_proof.read_bytes())
    lock = {"protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
            "previous_two_tier_sha256": digest(old_proof),
            "previous_removal_sha256": digest(PAIR_DIR / "results.json"),
            "fit_replayed_exactly": True, "late_ordinary_reference_read_before_fit": False,
            "formal_confirmation_scored": False}
    r.engine.save(output / "lock.json", lock)
    remove = removed_pairs(data, project)
    late = {d: short.make_frames(r, cfar, project, data, d, tuple(r.engine.SCOPES), model)
            for d in r.wind["LATE"]}
    results = {}
    for scope, (area, n) in r.engine.SCOPES.items():
        frames = {d: v[scope] for d, v in late.items()}
        arms = evaluate_scope(engine, frames, r, cfar, data, scope, floor(area / 1000),
                              remove, previous["scopes"][scope])
        results[scope] = {"arms": arms, "area_km2": area, "reference_ships": n}
        for name, arm in arms.items():
            values = arm["families"]["legacy_guard_cnn_by_date"]
            print(scope, name, {k: v["matched_by_shared_budget"] for k, v in values.items()
                               if k.startswith("confirmed_")}, flush=True)
    removed_counts = [sum(x["removed_by_date"].values()) for a, x in results["full"]["arms"].items()
                      if a != "original"]
    assert sorted(removed_counts) == [54, 70]
    r.engine.save(output / "results.json", {"scopes": results, "lock_sha256": digest(output / "lock.json"),
                  "formal_confirmation_scored": False})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.verify:
        with TemporaryDirectory(prefix="verify_recurrent_budget_") as t:
            stage = Path(t)
            run(a.project, a.data, stage)
            files = ("lock.json", "results.json")
            assert all((stage / f).read_bytes() == (HERE / f).read_bytes() for f in files)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {f: digest(HERE / f) for f in files},
            "formal_confirmation_scored": False}, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(a.project, a.data, HERE)
