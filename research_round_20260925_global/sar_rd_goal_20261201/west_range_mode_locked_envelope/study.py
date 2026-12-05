"""Use early negative-score boundaries to lock West Africa joint native RD rules."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
import torch

from envelope import fit_envelope, margins


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SHARED = PUBLIC / "west_pair_evidence_shared_budget"
PAIR = PUBLIC / "west_rd_reversible_pair_ranking"
MODE = PUBLIC / "west_rd_single_vh_range_mode_transfer"
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("paired", "mode_support", "common_hann", "second_half_phase_control",
        "matched_score_swap", "actual_range_mode")
CHARGED = ("explicit_nonship", "unmatched")
POINTS = ("cal_recall80", "cal_strict")
DIRECT = ("original", "inherited", "direct_pair")


class EarlyComplete(Exception):
    """Stop before the previously published source would load late references."""


@dataclass
class Frame:
    graph: object
    raw: np.ndarray
    inherited: np.ndarray
    groups: dict
    features: dict
    labels: np.ndarray
    edges: list


def read(path):
    return json.loads(path.read_bytes())


def write(path, record):
    path.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_lock(lock, phase):
    if phase == LATE and not lock.is_file():
        raise ValueError("Late-phase source reads require an early-only lock")


def pair_capture(common, project, data, destination, phase, lock):
    require_lock(lock, phase)
    source = load("pair_executable", PUBLIC / "west_rd_signed_union/study.py")
    objective = load("observed_pair_loss", PAIR / "objective.py").PairObjective(reversible=True)
    recorded = read(PAIR / "reversible_pairs_lock.json")
    original_fit, original_ranked = source.fit, source.ranked
    stored = {}

    def fit(*args, **kwargs):
        heads, receipt = original_fit(*args, **kwargs)
        receipt["pair_accounting"] = objective.receipt()
        for key in ("updates", "sample_slots", "initial_parameters_sha256", "exposure", "last_batch_losses",
                    "pair_accounting"):
            if receipt[key] != recorded["training"][key]:
                raise ValueError(f"Earlier pair fit differs in {key}")
        return heads, receipt

    def ranked(r, frames, arm, replica, gates):
        if tuple(frames) == phase and arm == "baseline" and replica == 0 and not stored:
            for day, (graph, inherited, delta, support) in frames.items():
                raw = r.engine.original(data, day, "full")
                np.testing.assert_array_equal(raw[:, 1:], inherited[:, 1:])
                residual = np.where(support["union"], delta["physical_quarter"][0], np.nan)
                stored[day] = (graph, raw, inherited[:, 0], residual, support["short"], support["old"], r)
        return original_ranked(r, frames, arm, replica, gates)

    def stop(calibrated):
        if calibrated != recorded["calibration"]:
            raise ValueError("Pair calibration differs from the published early thresholds")
        raise EarlyComplete

    with patch.multiple(source, fit=fit, ranked=ranked):
        try:
            source.run(project, data, destination, loss_fn=objective, objective="reversible_pair_budget",
                       protocol=SHARED / "PROTOCOL_ZH.md", fit_arms=("union_physical",),
                       union_readouts={"physical_quarter": common.quarter_readout},
                       select_early=stop if phase == EARLY else None)
        except EarlyComplete:
            if phase != EARLY:
                raise
        else:
            if phase != LATE:
                raise RuntimeError("Pair source did not stop at the early boundary")
            prior = read(PAIR / "reversible_pairs_results.json")["report"]
            replay = read(destination / "results.json")["report"]
            if prior != replay:
                raise ValueError("Earlier pair-ranking report did not reproduce")
    return stored


def mode_capture(project, data, destination, phase, lock):
    require_lock(lock, phase)
    module = load("mode_executable", MODE / "study.py")
    confirm = module.prior.shared.recalibrate.confirm
    prior_ranked, prior_report = confirm.ranked, module.prior.original_report
    stored = {}

    def ranked(r, frames, base, arm, width, cutoff):
        if tuple(frames) == phase and not stored:
            for day, (_, inputs, output) in frames.items():
                stored[day] = (inputs["stacked"], {name: output[name] for name in module.ARMS})
        return prior_ranked(r, frames, base, arm, width, cutoff)

    def before_late():
        raise EarlyComplete

    def report(r, cfar, early, late, *args, **kwargs):
        return prior_report(r, cfar, early, before_late if phase == EARLY else late, *args, **kwargs)

    with patch.object(confirm, "ranked", ranked), patch.object(module.prior.shared, "HERE", MODE):
        with patch.object(module.prior, "original_report", report):
            try:
                module.run(project, data, destination)
            except EarlyComplete:
                if phase != EARLY:
                    raise
            else:
                if phase != LATE:
                    raise RuntimeError("Range-mode source did not stop at the early boundary")
    names = ("lock.json",) if phase == EARLY else ("lock.json", "results.json")
    for name in names:
        if (destination / name).read_bytes() != (MODE / name).read_bytes():
            raise ValueError(f"Earlier waveform replay differs in {name} under the source thread setting")
    return stored


def assemble(pair, mode, gate):
    graph, raw, base, pair_delta, short, old, _ = pair
    stacked, penalties = mode
    np.testing.assert_array_equal(stacked[:, 1:], raw[:, 1:])
    np.testing.assert_allclose(stacked[:, 0], base, rtol=0, atol=1e-12)
    available = penalties["common_hann"] > 0.
    shared = np.column_stack((raw[:, 0], base, pair_delta, base + pair_delta))
    features = {name: shared for name in ("paired", "mode_support")}
    for name in ARMS[2:]:
        if not np.array_equal(penalties[name] > 0., available):
            raise ValueError("Physical heads use different usable windows")
        delta = np.where(available, -.5 * penalties[name], np.nan)
        features[name] = np.column_stack((shared, delta, base + delta))
    coarse = (raw[:, 0] >= gate).astype(int) + 2 * short + 4 * old
    groups = {name: coarse + 8 * available for name in ARMS}
    groups["paired"] = coarse

    labels, edges = [], []
    for _, row, col in raw:
        targets, other = graph.neighbors[graph.order[(row, col)]]
        labels.append("ship_neighbor" if targets else other)
        edges.append(targets)
    return Frame(graph, raw, base, groups, features, np.array(labels), edges)


def collect(common, project, data, work, phase, lock, gate):
    a, b = (work / (name + phase[0]) for name in ("pair", "mode"))
    a.mkdir()
    b.mkdir()
    with common.isolated_research_imports(project, PUBLIC):
        pair = pair_capture(common, project, data, a, phase, lock)
    with common.isolated_research_imports(project, PUBLIC):
        mode = mode_capture(project, data, b, phase, lock)
    if tuple(pair) != phase or tuple(mode) != phase:
        raise ValueError("Expected all registered ordered acquisitions")
    return {day: assemble(pair[day], mode[day], gate) for day in phase}, pair[phase[0]][-1].engine


def rank(engine, frames, scores):
    marked = {}
    for day, frame in frames.items():
        finite = np.isfinite(scores[day])
        calls = np.array(frame.raw[finite], dtype=np.float64, copy=True)
        calls[:, 0] = scores[day][finite]
        marked[day] = frame.graph.mark(calls)
    return engine.rank_inputs(marked)


def snapshot_points(api, rows, n, area, thresholds):
    return {tag: api.snapshot(rows, cut, n, area) if cut is not None else None
            for tag, cut in thresholds.items()}


def direct_scores(frames, arm):
    if arm == "original":
        return {day: frame.raw[:, 0] for day, frame in frames.items()}
    if arm == "inherited":
        return {day: frame.inherited for day, frame in frames.items()}
    return {day: np.where(np.isfinite(frame.features["paired"][:, 3]), frame.features["paired"][:, 3],
                          frame.inherited) for day, frame in frames.items()}


def calibrated(engine, frames, arm, bank):
    if bank is None:
        return rank(engine, frames, direct_scores(frames, arm))
    a, b = frames
    return rank(engine, frames, {a: margins(frames[a].features[arm], frames[a].groups[arm], bank[b]),
                                  b: margins(frames[b].features[arm], frames[b].groups[arm], bank[a])})


def early_bound(core, budget, frames, arm, target, cap):
    labels = np.concatenate([frame.labels for frame in frames.values()])
    positive = np.flatnonzero(labels == "ship_neighbor")
    table = np.vstack([frame.features[arm] for frame in frames.values()])
    group, rows, columns = [], [], []
    row_offset = col_offset = 0
    for day, frame in frames.items():
        group.extend([(day, int(x)) for x in frame.groups[arm]])
        for i, targets in enumerate(frame.edges):
            rows.extend([row_offset + i] * len(targets))
            columns.extend([col_offset + int(j) for j in targets])
        row_offset += len(frame.raw)
        col_offset += len(frame.graph.events)
    graph = csr_matrix((np.ones(len(rows), dtype=bool), (rows, columns)), shape=(row_offset, col_offset))[positive]
    required = core.forced_sets(table, labels, group, positive, CHARGED)
    answer = core.shared_curve(required, graph, cap)["matched_by_shared_budget"]
    certificate = budget.minimum_cost(required, graph, target=target, limit=32)
    return dict(capacity=answer, minimum=certificate, linkable_references=core.matching(graph, np.arange(len(positive))))


def prefix_target(rows, target):
    ordered = sorted((pair for date in rows.values() for pair in date), key=lambda row: -row[0])
    hits = 0
    for score, label in ordered:
        hits += label == "tp"
        if hits >= target:
            return float(score)
    return None


def run(project, data, work):
    if not work.is_dir():
        raise ValueError("Expected empty temporary research directory")
    with patch.object(sys, "path", [str(SHARED), *sys.path]):
        common = load("prior_pair_capacity", SHARED / "study.py")
    core = load("prior_exact_curve", PUBLIC / "west_budget_score_closure/closure.py")
    budget = load("prior_exact_cost", PUBLIC / "west_pair_verified_nonship_capacity/budget.py")
    gate = read(PUBLIC / "west_chart_nonship_linkage/lock.json")["original_thresholds"]["cal_recall80"]
    lock = work / "envelope_lock.json"
    early, first_api = collect(common, project, data, work, EARLY, lock, gate)
    n, area = first_api.EXPECTED_TRAIN_AND_LOCK
    assert n == 88 and sum(len(f.raw) for f in early.values()) == 11012
    api = first_api.earlier_score
    banks, designs, diagn = {}, {}, {}
    for arm in (*DIRECT, *ARMS):
        if arm in ARMS:
            banks[arm] = {day: fit_envelope(frame.features[arm], frame.groups[arm], np.isin(frame.labels, CHARGED))
                          for day, frame in early.items()}
            diagn[arm] = early_bound(core, budget, early, arm, (4 * n + 4) // 5, int(area // 1000))
        rows = calibrated(first_api, early, arm, banks.get(arm))
        cuts = api.summarize(rows, n, area) if any(rows.values()) else dict.fromkeys(POINTS)
        points = {tag: cuts[tag] for tag in POINTS}
        designs[arm] = dict(cutoffs=points, cross_day=snapshot_points(api, rows, n, area, points),
                            admitted={day: len(day_rows) for day, day_rows in rows.items()})
        print("Early", arm, {k: (p["tp"], p["fp"]) if p else None
                              for k, p in designs[arm]["cross_day"].items()}, diagn.get(arm), flush=True)
    write(lock, dict(early=designs, oracle=diagn, reference_ships=n, area_km2=area,
                     late_references_read=False, formal_confirmation_scored=False,
                     protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()))
    print("Early envelope and both workpoints locked before any late inputs.", flush=True)

    late, engine = collect(common, project, data, work, LATE, lock, gate)
    area, n = engine.SCOPES["full"]
    assert n == 165 and sum(len(f.raw) for f in late.values()) == 30606
    late_api, outcomes = engine.earlier_score, {}
    for arm in (*DIRECT, *ARMS):
        if arm in DIRECT:
            values = direct_scores(late, arm)
        else:
            values = {day: np.minimum.reduce([margins(frame.features[arm], frame.groups[arm], bank)
                                              for bank in banks[arm].values()])
                      for day, frame in late.items()}
        rows = rank(engine, late, values)
        freeze = snapshot_points(late_api, rows, n, area, designs[arm]["cutoffs"])
        point = late_api.snapshot(rows, prefix_target(rows, (4 * n + 4) // 5), n, area)
        outcomes[arm] = dict(frozen=freeze, retrospective_same132=point,
                             admitted={day: len(day_rows) for day, day_rows in rows.items()})
        print("Late", arm, {k: (p["tp"], p["fp"]) if p else None for k, p in freeze.items()},
              None if point is None else (point["tp"], point["fp"]), flush=True)
    write(work / "results.json", dict(area_km2=area, reference_ships=n, outcomes=outcomes,
                                      formal_confirmation_scored=False, lock_sha256=sha256(lock.read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("envelope_lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in names):
        raise ValueError("Use --verify exactly when both original outputs exist")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_envelope_", dir=args.data) as scratch:
        work = Path(scratch)
        run(args.project, args.data, work)
        hashes = {}
        for name in names:
            data = (work / name).read_bytes()
            if args.verify:
                if (HERE / name).read_bytes() != data:
                    raise ValueError(f"Independent replay differs in {name}")
                hashes[name] = sha256(data).hexdigest()
            else:
                with (HERE / name).open("xb") as file:
                    file.write(data)
        if args.verify:
            write(HERE / "verification.json", dict(byte_exact=hashes, formal_confirmation_scored=False))


if __name__ == "__main__":
    main()
