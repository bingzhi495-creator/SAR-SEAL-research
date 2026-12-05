"""Test early shoreline partitioning and freeze cross-acquisition negative envelopes."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("existing_shore_replay", PUBLIC / "west_shore_frozen_transfer" / "study.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
REPLAY, early_cuts, load, read, shore_classes, write = (
    prior.REPLAY, prior.early_cuts, prior.load, prior.read, prior.shore_classes, prior.write,
)
from envelope import fit_envelope, margins

ARMS = ("paired", "common_hann", "actual_range_mode")
POLICIES = {"unsplit": 1, "gshhg_binary": 2, "gshhg_three_classes": 3}


def encode(coast, shore_count):
    return np.minimum(np.asarray(coast), shore_count - 1)


def fit_branch(x, group, coast, charged, shore_count):
    group = np.asarray(group)
    fallback = fit_envelope(x, group, charged)
    specific = {} if shore_count == 1 else fit_envelope(
        x, group * shore_count + encode(coast, shore_count), charged)
    return shore_count, fallback, specific


def branch_score(x, group, coast, bank):
    shore_count, fallback, specific = bank
    group = np.asarray(group)
    score = margins(x, group, fallback)
    encoded = group * shore_count + encode(coast, shore_count)
    if specific:
        chosen = np.isin(encoded, tuple(specific))
        score[chosen] = margins(x[chosen], encoded[chosen], specific)
    return score


def bank_receipt(bank):
    return {str(g): {"frontier": [[float(v) if np.isfinite(v) else None for v in row]
                                 for row in anchors],
                     "scale": spread.tolist()}
            for g, (anchors, spread) in sorted(bank.items())}


def scores(frames, coast, arm, banks, cross):
    result = {}
    first, second = banks
    for day, frame in frames.items():
        keys = (second if day == first else first,) if cross else tuple(banks)
        incoming = [branch_score(frame.features[arm], frame.groups[arm], coast[day], banks[key])
                    for key in keys]
        result[day] = np.minimum.reduce(incoming)
    return result


def oracle(core, budget, frames, coastal, arm, shore_count, date_split):
    # The existing exact solver uses the per-frame group as its second key.
    # In the pooled case route through the same solver with a unified date key.
    labels = np.concatenate([frame.labels for frame in frames.values()])
    truth = np.flatnonzero(labels == "ship_neighbor")
    table = np.vstack([frame.features[arm] for frame in frames.values()])
    strata, rows, ships = [], [], []
    row_offset = ship_offset = 0
    for day, frame in frames.items():
        group = frame.groups[arm] * shore_count + encode(coastal[day], shore_count)
        strata.extend([(day if date_split else "pooled", int(g)) for g in group])
        for index, targets in enumerate(frame.edges):
            rows.extend([row_offset + index] * len(targets))
            ships.extend([ship_offset + int(j) for j in targets])
        row_offset += len(frame.raw)
        ship_offset += len(frame.graph.events)
    graph = REPLAY.csr_matrix((np.ones(len(rows), dtype=bool), (rows, ships)),
                              shape=(row_offset, ship_offset))[truth]
    required = core.forced_sets(table, labels, strata, truth, REPLAY.CHARGED)
    curve = core.shared_curve(required, graph, 1)["matched_by_shared_budget"]
    cert = budget.minimum_cost(required, graph, target=71, limit=32)
    proven = cert["certified_minimum"]
    if proven is not None and (proven <= 1) != (curve[1] >= 71):
        raise ValueError("Shared one-alert curve and certified minimum disagree")
    return dict(capacity=curve, minimum=cert,
                linkable_references=core.matching(graph, np.arange(len(truth))))


def support(frames, coast):
    return {day: {str(k): {
        "candidates": int((coast[day] == k).sum()),
        "ship_neighbor_rows": int(((coast[day] == k) & (frame.labels == "ship_neighbor")).sum()),
        "explicit_nonship": int(((coast[day] == k) & (frame.labels == "explicit_nonship")).sum()),
        "unmatched": int(((coast[day] == k) & (frame.labels == "unmatched")).sum())
    } for k in range(3)} for day, frame in frames.items()}


def score_coverage(frames, coast, prediction):
    return {day: {str(k): int(((coast[day] == k) & np.isfinite(prediction[day])).sum())
                  for k in range(3)} for day in frames}


def run(project, data, work):
    started = work / "lock.json"
    with patch.object(sys, "path", [str(REPLAY.SHARED), *sys.path]):
        common = REPLAY.load("early_shore_common", REPLAY.SHARED / "study.py")
    core = load("early_shore_closure", PUBLIC / "west_budget_score_closure" / "closure.py")
    budget = load("early_shore_minimum", PUBLIC / "west_pair_verified_nonship_capacity" / "budget.py")
    gate = read(PUBLIC / "west_chart_nonship_linkage" / "lock.json")["original_thresholds"]["cal_recall80"]
    with common.isolated_research_imports(project, PUBLIC):
        early, engine = REPLAY.collect(common, project, data, work, REPLAY.EARLY, started, gate)
        shore_early = shore_classes(project, data, engine, early)
    n, area = engine.EXPECTED_TRAIN_AND_LOCK
    if (n, area, sum(len(f.raw) for f in early.values())) != (88, 1230.6768, 11012):
        raise ValueError("The published early survey universe changed")
    original = read(REPLAY.HERE / "envelope_lock.json")
    archives, designs, oracles = {}, {}, {}
    for arm in ARMS:
        for policy, count in POLICIES.items():
            key = f"{arm}/{policy}"
            oracles[key] = {name: oracle(core, budget, early, shore_early, arm, count, by_date)
                            for name, by_date in (("date_strata", True), ("pooled", False))}
            per_day = {day: fit_branch(frame.features[arm], frame.groups[arm], shore_early[day],
                                       np.isin(frame.labels, REPLAY.CHARGED), count)
                       for day, frame in early.items()}
            prediction = scores(early, shore_early, arm, per_day, cross=True)
            ranked = REPLAY.rank(engine, early, prediction)
            thresholds = early_cuts(ranked, n, area)
            points = REPLAY.snapshot_points(engine.earlier_score, ranked, n, area, thresholds)
            memory = {}
            for day, (_, default, coast_bank) in per_day.items():
                memory[day] = {"fallback": bank_receipt(default), "coastal": bank_receipt(coast_bank)}
            designs[key] = dict(thresholds=thresholds, points=points,
                                finite_scores=score_coverage(early, shore_early, prediction),
                                envelope_sha256=sha256(str(memory).encode()).hexdigest(),
                                frontier_sizes={day: {kind: {g: len(info["frontier"]) for g, info in bank.items()}
                                                     for kind, bank in banks.items()}
                                                for day, banks in memory.items()})
            archives[key] = per_day
            if count == 1 and oracles[key]["date_strata"] != original["oracle"][arm]:
                raise ValueError(f"Original early upper bound changed for {arm}")
            print("July", key, "oracle", oracles[key]["date_strata"]["capacity"],
                  "minimum", oracles[key]["date_strata"]["minimum"]["lower_bound"],
                  "locked", {k: (v["tp"], v["fp"]) if v else None for k, v in points.items()}, flush=True)
    write(started, dict(protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                        early_population=dict(candidates=11012, ships=n, area_km2=area),
                        early_support=support(early, shore_early), oracle=oracles,
                        designs=designs, late_references_read=False,
                        formal_confirmation_scored=False))
    print("July envelopes and thresholds locked before late replay.", flush=True)
    with common.isolated_research_imports(project, PUBLIC):
        late, engine = REPLAY.collect(common, project, data, work, REPLAY.LATE, started, gate)
        shore_late = shore_classes(project, data, engine, late)
    area, n = engine.SCOPES["full"]
    if (n, area, sum(len(f.raw) for f in late.values())) != (165, 3207.8956, 30606):
        raise ValueError("The published late survey universe changed")
    totals = np.bincount(np.concatenate(list(shore_late.values())), minlength=3)
    np.testing.assert_array_equal(totals, [27660, 2291, 655])
    output = {}
    for key, bank in archives.items():
        arm, _ = key.split("/")
        prediction = scores(late, shore_late, arm, bank, cross=False)
        ranked = REPLAY.rank(engine, late, prediction)
        frozen = REPLAY.snapshot_points(engine.earlier_score, ranked, n, area, designs[key]["thresholds"])
        cut = REPLAY.prefix_target(ranked, 132)
        same = engine.earlier_score.snapshot(ranked, cut, n, area) if cut is not None else None
        output[key] = dict(frozen=frozen, retrospective_same132=same,
                           finite_scores=score_coverage(late, shore_late, prediction))
        print("Late", key, {k: (v["tp"], v["fp"]) if v else None for k, v in frozen.items()}, flush=True)
    write(work / "results.json", dict(
        lock_sha256=sha256(started.read_bytes()).hexdigest(),
        late_population=dict(candidates=30606, ships=n, area_km2=area),
        late_support=support(late, shore_late), results=output, formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in names):
        raise ValueError("Use --verify when prior receipts exist")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_early_shore_", dir=args.data) as tmp:
        work = Path(tmp)
        run(args.project, args.data, work)
        if args.verify:
            for name in names:
                if (work / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent bytes differ at {name}")
            write(HERE / "verification.json", dict(
                byte_exact={name: sha256((work / name).read_bytes()).hexdigest() for name in names},
                formal_confirmation_scored=False))
        else:
            for name in names:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
