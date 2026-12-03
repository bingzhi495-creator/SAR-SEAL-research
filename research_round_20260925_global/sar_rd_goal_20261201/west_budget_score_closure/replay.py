"""Replay registered short and legacy scores and certify exact shared-budget limits."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import floor
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
import torch

from closure import matching, forced_sets, shared_curve

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC / "west_short_cnn_scene"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def registered_code(project):
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    base = sys.path[:]
    try:
        sys.path.insert(0, str(PARENT))
        short = SimpleNamespace(**runpy.run_path(str(PARENT / "scene_train.py")))
    finally:
        sys.path[:] = base
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    return r, cfar, short


def detect_roles(r, frames, scope, cfar, data, only_high, include_legacy=False):
    scores = []
    groups = []
    roles = []
    graph_rows = []
    graph_refs = []
    n_rows = n_refs = 0
    for date, (graph, original, short_scores) in frames.items():
        high = original[:, 0] >= r.CUT
        take = high if only_high else np.ones(len(original), dtype=bool)
        p = original[take]
        z = short_scores[take]
        joined = [p[:, :1], z[:, [0, 3, 4]]]
        if only_high or include_legacy:
            partial = p[:, 0] >= r.CUT
            known, _ = cfar.measure(r, data, date, {scope: p[partial]})
            full = np.full((len(p), len(cfar.ARMS)), np.nan)
            full[partial] = known[scope]
            joined.append(full)
        scores.append(np.column_stack(joined))
        groups.extend([date] * len(p))
        for i, (_, row, col) in enumerate(p):
            houses, other = graph.neighbors[graph.order[(row, col)]]
            graph_rows.extend([n_rows + i] * len(houses))
            graph_refs.extend([n_refs + int(index) for index in houses])
            roles.append("ship_neighbor" if len(houses) else other)
        n_rows += len(p)
        n_refs += len(graph.events)
    graph = csr_matrix((np.ones(len(graph_rows), dtype=bool), (graph_rows, graph_refs)),
                       shape=(n_rows, n_refs))
    return np.vstack(scores), np.array(roles), groups, graph


def ordered_thresholds(values, roles, positive, graph, charged, budget):
    negative = np.sort(values[np.isin(roles, charged)])[::-1]
    counts = []
    for b in range(budget + 1):
        cut = negative[b] if b < len(negative) else -np.inf
        counts.append(matching(graph, np.flatnonzero(values[positive] > cut)))
    return counts


def evaluate(scores, roles, days, edges, budget, families, high_gate=None):
    positive = np.flatnonzero(roles == "ship_neighbor")
    graph = edges[positive]
    cases = {
        "confirmed_nonships_only": ("explicit_nonship",),
        "confirmed_plus_unmatched": ("explicit_nonship", "unmatched"),
    }
    records = {}
    for name, (columns, by_date) in families.items():
        coeff = scores[:, columns]
        signatures = np.isfinite(coeff)
        parts = ("",) * len(days) if high_gate is None else np.where(scores[:, 0] >= high_gate, "high", "low")
        keys = [tuple(s) + ((d,) if by_date else ()) + ((p,) if p else ())
                for s, d, p in zip(signatures, days, parts, strict=True)]
        records[name] = {
            "coverage_counts": {
                "".join("Y" if b else "N" for b in k[:len(columns)]) +
                "".join("_" + tag for tag in k[len(columns):]): v
                for k, v in sorted(Counter(keys).items())
            },
            "priority_variables": list(columns),
            "uses_date_as_free_stratum": by_date,
        }
        for key, charge in cases.items():
            required = forced_sets(coeff, roles, keys, positive, charge)
            info = shared_curve(required, graph, budget)
            records[name][key] = info
            if len(columns) == 1 and not by_date and high_gate is None:
                brute = ordered_thresholds(coeff[:, 0], roles, positive, graph, charge, budget)
                assert brute == info["matched_by_shared_budget"]
    return {
        "geometry_only_max_match": matching(graph, np.arange(len(positive))),
        "role_counts_before_matching": dict(Counter(roles)),
        "families": records,
    }


def run(project, data, out, include_joint=False):
    t0 = time.perf_counter()
    r, cfar, short = registered_code(project)
    model, fit_log = short.fit(r, project, data)
    prior_file = PARENT / "lock.json"
    registered = json.loads(prior_file.read_bytes())
    assert fit_log == registered["fit"]
    print("Registered July fitting record exactly replayed", flush=True)
    proof = {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "registered_training_sha256": digest(prior_file),
        "fit_replayed_exactly": True,
        "late_ordinary_reference_read_before_training_replay": False,
        "formal_confirmation_scored": False,
    }
    r.engine.save(out / "lock.json", proof)
    late = {d: short.make_frames(r, cfar, project, data, d, tuple(r.engine.SCOPES), model)
            for d in r.wind["LATE"]}
    families_all = {
        "original": ((0,), False),
        "guard_added": ((0, 1), False),
        "guard_cnn_added": ((0, 1, 2, 3), False),
        "guard_cnn_by_date": ((0, 1, 2, 3), True),
    }
    families_high = {
        "original": ((0,), False),
        "legacy_and_guard": ((0, 1, 4, 5, 6, 7, 8), False),
        "legacy_guard_and_cnn": ((0, 1, 2, 3, 4, 5, 6, 7, 8), False),
        "legacy_guard_cnn_by_date": ((0, 1, 2, 3, 4, 5, 6, 7, 8), True),
    }
    aggregate = {}
    joint = {}
    for scope, (area, n) in r.engine.SCOPES.items():
        frames = {d: v[scope] for d, v in late.items()}
        cap = floor(area / 1000)
        base_rows = short.rank(r, frames, "original", 0, registered["scale"])
        base = r.engine.earlier_score.snapshot(base_rows, r.CUT, n, area)
        aggregate[scope] = {
            "original_operating_point": base,
            "reference_positions": n, "area_km2": area, "budget": cap,
            "all_proposals": evaluate(*detect_roles(r, frames, scope, cfar, data, only_high=False),
                                      cap, families_all),
            "original_high_proposals": evaluate(*detect_roles(r, frames, scope, cfar, data, only_high=True),
                                                cap, families_high),
        }
        for key in ("all_proposals", "original_high_proposals"):
            layer = aggregate[scope][key]
            print(scope, key, layer["geometry_only_max_match"],
                  {a: [v[c]["matched_by_shared_budget"] for c in
                       ("confirmed_nonships_only", "confirmed_plus_unmatched")]
                   for a, v in layer["families"].items()}, flush=True)
        if include_joint:
            families_joint = {
                "legacy_and_guard": ((0, 1, 4, 5, 6, 7, 8), False),
                "legacy_guard_and_cnn": ((0, 1, 2, 3, 4, 5, 6, 7, 8), False),
                "legacy_and_guard_by_date": ((0, 1, 4, 5, 6, 7, 8), True),
                "legacy_guard_cnn_by_date": ((0, 1, 2, 3, 4, 5, 6, 7, 8), True),
            }
            values = detect_roles(r, frames, scope, cfar, data, only_high=False, include_legacy=True)
            joint[scope] = evaluate(*values, cap, families_joint, high_gate=r.CUT)
            print(scope, "two-tier", {a: [v[c]["matched_by_shared_budget"] for c in
                                      ("confirmed_nonships_only", "confirmed_plus_unmatched")]
                  for a, v in joint[scope]["families"].items()}, flush=True)
    assert (aggregate["full"]["original_operating_point"]["tp"],
            aggregate["full"]["original_operating_point"]["fp"]) == (136, 631)
    r.engine.save(out / "results.json", {"scopes": aggregate,
         "input_columns": ["original", "guard3", "cnn_100_lower", "cnn_300_lower", *cfar.ARMS],
         "local_saved_scores_or_weights": False, "lock_sha256": digest(out / "lock.json"),
         "formal_confirmation_scored": False})
    if include_joint:
        r.engine.save(out / "joint_coverage.json", {
            "scopes": joint, "regime_threshold_original_rd": r.CUT,
            "joint_protocol_sha256": digest(HERE / "JOINT_SCOPE_ZH.md"),
            "original_result_sha256": digest(out / "results.json"),
            "formal_confirmation_scored": False,
        })
    print(f"Run completed in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--add-joint", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.verify or a.add_joint:
        with TemporaryDirectory(prefix="verify_west_shared_budget_") as stage:
            copy = Path(stage)
            run(a.project, a.data, copy, include_joint=True)
            names = ("lock.json", "results.json")
            assert all((copy / n).read_bytes() == (HERE / n).read_bytes() for n in names)
            supplemental = "joint_coverage.json"
            if a.add_joint:
                with (HERE / supplemental).open("xb") as f:
                    f.write((copy / supplemental).read_bytes())
            else:
                assert (copy / supplemental).read_bytes() == (HERE / supplemental).read_bytes()
                (HERE / "verification.json").write_text(json.dumps({
                    "byte_exact": {n: digest(HERE / n) for n in (*names, supplemental)},
                    "formal_confirmation_scored": False}, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(a.project, a.data, HERE)
