"""Measure transfer of ordinary short-window identity models to native spectral proposals."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / "west_native_spectral_proposals"
SHORT = PUBLIC / "west_short_cnn_scene"
STRICT = PUBLIC / "west_preserved_score_distribution/lock.json"
ARM_SOURCE = {"guard": "guard3", "cnn100": "cnn_100_lower",
              "cnn300": "cnn_300_lower", "wrong_window": "cnn_300_lower"}
ARMS = ("spectral", *ARM_SOURCE)
FIELDS = ("total", "matches", "extra", "explicit_nonship", "unmatched",
          "duplicate", "ignored", "old_unreachable")
EQUAL_COUNTS = (3, 12)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fused_rank(spectrum, identity):
    return (rankdata(spectrum) + rankdata(identity)) / (2. * (len(spectrum) + 1))


def preferred_trial(trials, base_tp, base_extra, area_budget):
    eligible = []
    for item in trials:
        tp, extra = base_tp + item["matches"], base_extra + item["extra"]
        if extra <= area_budget and 10*tp >= 9*(tp+extra):
            eligible.append(item)
    if not eligible:
        return None
    return min(eligible, key=lambda item: (-item["matches"], item["extra"], item["total"]))


def proposed_order(source, short, r, project, data, day, known_proposals, models):
    result = {a: {} for a in ARMS}
    for band in source.BANDS:
        rows = known_proposals["real_concentration", band]
        signals = source_short_windows(r, project, data, day, rows)
        assert short.eligible(signals).all()
        prediction = short.features(signals, models) if len(rows) else np.empty((0, len(short.ARMS)-1))
        for arm in ARMS:
            if arm == "spectral":
                scores = rankdata(rows[:, 0]) / (len(rows) + 1)
            else:
                evidence = prediction[:, short.ARMS.index(ARM_SOURCE[arm]) - 1]
                if arm == "wrong_window":
                    evidence = np.roll(evidence, max(1, len(evidence)//3))
                scores = fused_rank(rows[:, 0], evidence)
            order = np.lexsort((rows[:, 2], rows[:, 1], -rows[:, 0], -scores))
            result[arm][band] = np.column_stack((scores[order], rows[order, 1:]))
    return result


def source_short_windows(r, project, data, day, rows):
    from vh_reader import measure
    return measure(r, project, data, day, rows[:, 1:].astype(int))


def graph_for(r, source, project, data, day, pack):
    original, _, measured, origin, _ = pack
    points = np.vstack((original, *(measured["real_concentration", b] for b in source.BANDS)))
    _, first = np.unique(points[:, 1:], axis=0, return_index=True)
    points = points[first]
    if day == source.DAYS[0]:
        refs, grid = r.engine.references(project, data, day)
        graph, _ = r.engine.scene(points, r.engine.sphere(points, grid), refs)
    else:
        refs = r.engine.audit.references(project, data, day, origin)["full"]
        graph = r.engine.scene_for(points, refs, origin)
    outside = graph.ship_ids - graph.potential(graph.order[tuple(row[1:])] for row in original)
    return graph, outside


def evaluate_prefix(graph, base, picks, outside):
    marked_base = graph.mark(base)
    low = base[:, 0].min() if len(base) else 0.
    later = picks.copy()
    later[:, 0] = low - 1. - np.arange(len(later)) / max(1, len(later))
    combined = graph.mark(np.vstack((base, later)))
    assert combined[:len(marked_base)] == marked_base
    incremental = combined[len(marked_base):]
    tally = Counter(row[1] for row in incremental)
    new = {row[2] for row in incremental if row[1] == "tp"}
    return {"total": len(later), "matches": tally["tp"],
            "extra": sum(tally[x] for x in ("explicit_nonship", "unmatched", "duplicate")),
            "explicit_nonship": tally["explicit_nonship"], "unmatched": tally["unmatched"],
            "duplicate": tally["duplicate"], "ignored": tally["ignored"],
            "old_unreachable": len(outside & new)}


def rank_slice(source, rows, cutoff):
    arrays = [rows[b][:source.CAP] for b in source.BANDS]
    points = source.joined(arrays)
    return points[points[:, 0] >= cutoff] if cutoff is not None else points[:0]


def before_late(r, source, project, data, pack, prepared, strict_base):
    day = source.DAYS[0]
    base = pack[0][pack[0][:, 0] >= strict_base["threshold"]]
    graph, outside = graph_for(r, source, project, data, day, pack)
    original = Counter(row[1] for row in graph.mark(base))
    assert original["tp"] == strict_base["days"][day]["tp"]
    assert sum(original[k] for k in ("explicit_nonship", "unmatched", "duplicate")) == 0
    all_arms = {}
    area_budget = int(r.engine.EXPECTED_TRAIN_AND_LOCK[1] // 1000)
    for arm, bands in prepared.items():
        points = source.joined([bands[b][:source.CAP] for b in source.BANDS])
        score_thresholds = [None, *[float(x) for x in np.unique(points[:, 0])[::-1]]]
        trials = []
        for cutoff in score_thresholds:
            pp = points[:0] if cutoff is None else points[points[:, 0] >= cutoff]
            trials.append({"cutoff": cutoff, **evaluate_prefix(graph, base, pp, outside)})
        best = preferred_trial(trials, strict_base["tp"], strict_base["fp"], area_budget)
        all_arms[arm] = {"selected": best, "all_supported_input_roles": {
            b: evaluate_prefix(graph, base, bands[b], outside) for b in source.BANDS}, "trials": trials}
    return {"arms": all_arms, "july24_base_roles": dict(original), "area_extra_budget": area_budget,
            "formal_confirmation_scored": False, "late_references_read_before_lock": False}


def test_day(r, source, project, data, day, pack, scores, locked, cutoff, prior_rules):
    old, _, measured, origin, diagnostic = pack
    high = old[old[:, 0] >= r.CUT]
    strict = old[old[:, 0] >= cutoff]
    graph, outside = graph_for(r, source, project, data, day, pack)
    old_raw_picks = source.joined(source.activated(measured["real_concentration", b],
                                        prior_rules["real_concentration", b]) for b in source.BANDS)
    raw_audit = evaluate_prefix(graph, high, old_raw_picks, outside)
    by_arm = {}
    for arm, full in scores.items():
        selection = locked["arms"][arm]["selected"]
        selected = rank_slice(source, full, selection["cutoff"] if selection else None)
        matched = {b: {str(n): evaluate_prefix(graph, high, full[b][:n], outside) for n in EQUAL_COUNTS}
                   for b in source.BANDS}
        by_arm[arm] = {"frozen_append_to_original_strict": evaluate_prefix(graph, strict, selected, outside),
                       "same_count_append_to_original_high": matched}
    return {"scope": diagnostic, "prior_frozen_raw_append_to_high": raw_audit,
            "original_high_roles": dict(Counter(row[1] for row in graph.mark(high))),
            "original_strict_roles": dict(Counter(row[1] for row in graph.mark(strict))), "methods": by_arm}


def run(project, data, out):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(SHORT), *[str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]]
    source = SimpleNamespace(**runpy.run_path(str(SOURCE / "search.py")))
    short = SimpleNamespace(**runpy.run_path(str(SHORT / "scene_train.py")))
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    strict_point = json.loads(STRICT.read_bytes())["arms"]["original"]["trials"][0]["strict"]
    old_lock = json.loads((SOURCE / "lock.json").read_bytes())
    models, receipt = short.fit(r, project, data)
    assert receipt == json.loads((SHORT / "lock.json").read_bytes())["fit"]
    day = source.DAYS[0]
    early = source.prepare(r, project, data, day)
    assert early[-1] == old_lock["early_support"]
    prior_rules = source.cutoffs(early[2])
    assert {f"{m}_{b}": v for (m,b), v in prior_rules.items()} == old_lock["candidate_admission"]
    early_scores = proposed_order(source, short, r, project, data, day, early[2], models)
    lock = before_late(r, source, project, data, early, early_scores, strict_point)
    lock.update(july=day, training=receipt, inherited_original_strict=strict_point,
                protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"))
    path = out / "lock.json"
    r.engine.save(path, lock)
    print("Frozen strict cascade before late roles", flush=True)
    report = {}
    for day in source.DAYS[1:]:
        view = source.prepare(r, project, data, day)
        ranks = proposed_order(source, short, r, project, data, day, view[2], models)
        report[day] = test_day(r, source, project, data, day, view, ranks, lock,
                               strict_point["threshold"], prior_rules)

    def sum_records(records):
        return {k: int(sum(rec[k] for rec in records)) for k in FIELDS}

    before = sum_records([v["prior_frozen_raw_append_to_high"] for v in report.values()])
    assert (before["total"], before["matches"], before["extra"], before["old_unreachable"]) == (43, 2, 41, 1)
    pooled = {arm: {"frozen_append_to_original_strict": sum_records([
        v["methods"][arm]["frozen_append_to_original_strict"] for v in report.values()]),
        "same_count_append_to_original_high": {band: {str(n): sum_records([
            v["methods"][arm]["same_count_append_to_original_high"][band][str(n)] for v in report.values()])
            for n in EQUAL_COUNTS} for band in source.BANDS}} for arm in ARMS}
    old_strict = [v["original_strict_roles"] for v in report.values()]
    assert sum(x.get("tp", 0) for x in old_strict) == 5
    assert sum(x.get(k, 0) for k in ("explicit_nonship", "unmatched", "duplicate") for x in old_strict) == 4
    area, references = r.engine.SCOPES["full"]
    r.engine.save(out / "results.json", {"by_day": report, "pooled": pooled,
                    "prior_frozen_raw_append_to_high": before, "lock_sha256": digest(path),
                    "area_km2": area, "ship_references": references,
                    "formal_confirmation_scored": False})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.verify:
        with TemporaryDirectory(prefix="verify_spectral_cascade_") as temp:
            stage = Path(temp)
            run(args.project, args.data, stage)
            names = ("lock.json", "results.json")
            assert all((stage / n).read_bytes() == (HERE / n).read_bytes() for n in names)
        note = {"byte_exact": {n: digest(HERE/n) for n in names},
                "formal_confirmation_scored": False}
        (HERE / "verification.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
