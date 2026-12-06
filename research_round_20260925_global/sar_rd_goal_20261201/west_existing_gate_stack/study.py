"""Combine locked native RD gates with the inherited local RD work point."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
COMPLEMENT = "west_rd_registered_gate_complement"
CONFIRM = "west_rd_confirm_only_demote"
NARROW = "west_rd_guard_transfer"
RANK = ("baseline", "both", "vote2", "narrow", "vote1", "either")
FILES = ("lock.json", "results.json")


def choices(votes, narrow):
    any_gate = votes.any(axis=1)
    return dict(baseline=np.zeros(len(narrow), dtype=bool), both=any_gate & narrow,
                vote2=votes.sum(axis=1) >= 2, narrow=narrow, vote1=any_gate,
                either=any_gate | narrow)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same_positions(source, target):
    columns = {tuple(row[1:]): i for i, row in enumerate(target)}
    idx = np.asarray([columns[tuple(row[1:])] for row in source], dtype=int)
    np.testing.assert_array_equal(source[:, 1:], target[idx, 1:])
    return idx


def measures(r, cfar, ridge, sub, track, transfer, gates, narrow_cut, data, project, days, joint):
    half = ridge.half_contrast

    def merged(cfar, traces):
        z = half(cfar, traces)
        s = sub.physical_readout(cfar, traces)
        t = track.physical_readout(cfar, traces)
        return np.column_stack((z[:, 2], s[:, 0], s[:, 2], t[:, 0], t[:, 1], z[:, 3]))

    with patch.dict(ridge.measure.__globals__, dict(half_contrast=merged,
                         ARMS=tuple(arm[0] for arm in joint.GATES))):
        measured, receipt = ridge.observations(r, cfar, data, project, days)
    common = joint.positions(measured, gates)
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK if days == r.wind["EARLY"] else (
        r.engine.SCOPES["full"][1], r.engine.SCOPES["full"][0])
    joint.verify_separate(r, common, n, area, early=days == r.wind["EARLY"])
    out = {}
    for day, (graph, high, fail) in common.items():
        narrow, meta = transfer.measure(r, data, day, ("full",))
        all_calls, same, values = narrow["full"]
        np.testing.assert_array_equal(high, same)
        supported = np.isfinite(values).all(axis=1)
        reject = supported & (values[:, transfer.ARM_NAMES.index("joshi_k")] < narrow_cut)
        masks = {}
        for key, m in choices(fail, reject).items():
            select = np.zeros(len(all_calls), dtype=bool)
            select[all_calls[:, 0] >= r.CUT] = m
            masks[key] = select
        out[day] = (graph, all_calls, masks)
        receipt[day] = {**receipt[day], "narrow": meta}
    old = transfer.rank(r, {d: (g, calls[calls[:, 0] >= r.CUT], np.empty((0, 0)))
                            for d, (g, calls, _) in out.items()}, whole=True)
    assert r.engine.earlier_score.snapshot(old, r.CUT, n, area)["tp"] in (71, 136)
    return out, receipt


def build(confirm, r, cfar, local, project, data, day, fit, local_fit, settings, width, physical, notes):
    pg, original, masks = physical
    graph, sources, penalties = confirm.assemble(
        r, cfar, local, project, data, day, fit, local_fit, settings["strength"], notes)
    np.testing.assert_array_equal(sources["original"], original)
    assert graph.order == pg.order and graph.neighbors == pg.neighbors
    stacked = confirm.demote(sources["local"], penalties["aligned_global"], width)
    return graph, dict(original=original, stacked=stacked), masks


def evaluate(r, frames, base, option, cut, n, area):
    marks = {day: graph.mark(scores[base][~masks[option]])
             for day, (graph, scores, masks) in frames.items()}
    ranking = r.engine.rank_inputs(marks)
    point = r.engine.earlier_score.snapshot(ranking, cut, n, area)
    ids = {d: {row[2] for row in rows if row[1] == "tp" and row[0] >= cut}
           for d, rows in marks.items()}
    return point, ids, ranking


def workpoints(r, frames, cuts, n, area, cfar=None):
    out = {}
    for base, cut in cuts.items():
        before, original_ids, _ = evaluate(r, frames, base, "baseline", cut, n, area)
        arms = {}
        for key in RANK:
            point, ids, ranking = evaluate(r, frames, base, key, cut, n, area)
            value = dict(point=point, by_day={d: dict(lost=len(original_ids[d] - arrived),
                         gained=len(arrived - original_ids[d])) for d, arrived in ids.items()})
            if cfar is not None:
                goal = (4 * n + 4) // 5
                _, at = cfar.prefix_metrics(ranking, goal)
                api = r.engine.earlier_score
                limit = api.summarize(ranking, n, area)
                value["same132"] = api.snapshot(ranking, at, n, area)
                value["strict_budget"] = api.snapshot(ranking, limit["area_precision90"], n, area)
            arms[key] = value
        eligible = [k for k in RANK if all(x["lost"] == 0 for x in arms[k]["by_day"].values())]
        picked = min(eligible, key=lambda k: (arms[k]["point"]["fp"],
                     arms[k]["point"]["breakdown"].get("explicit_nonship", 0), RANK.index(k)))
        out[base] = dict(variants=arms, original_point=before)
        if cfar is None:
            out[base]["selected"] = picked
    return out


def overlaps(r, frames, base, cut, n, area):
    role_table, detailed = {}, {}
    for day, (graph, scores, masks) in frames.items():
        before = scores[base]
        idx = same_positions(before, scores["original"])
        assert np.array_equal(idx, np.arange(len(idx)))
        role_by_index = {row[3]: row[1] for row in graph.mark(before) if row[0] >= cut}
        a, b = masks["vote1"], masks["narrow"]
        common_rows = {k: Counter() for k in ("neither", "five_only", "narrow_only", "both")}
        for index, role in role_by_index.items():
            name = ("both" if b[index] else "five_only") if a[index] else ("narrow_only" if b[index] else "neither")
            original_side = "above_original_cut" if scores["original"][index, 0] >= r.CUT else "below_original_cut"
            common_rows[name][role] += 1
            detailed.setdefault(day, {}).setdefault(original_side, Counter())[role] += 1
        role_table[day] = common_rows
    oracle = {}
    for day, (graph, scores, masks) in frames.items():
        base_scores = scores[base]
        fails = masks["either"]
        ideal = np.array([not refs and role in ("explicit_nonship", "unmatched")
                          for refs, role in (graph.neighbors[graph.order[tuple(row[1:])]]
                          for row in base_scores)])
        oracle[day] = graph.mark(base_scores[~(ideal & fails)])
    point = r.engine.earlier_score.snapshot(r.engine.rank_inputs(oracle), cut, n, area)
    return dict(role_table=role_table, base_support= detailed, ideal_remove_nonadjacent_charged=point)


def run(project, data, folder, *, observer=None):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/n) for n in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    gate_dir, confirmed = PUBLIC / COMPLEMENT, PUBLIC / CONFIRM
    sys.path[:0] = [str(gate_dir), str(confirmed)]
    import confirm
    joint = confirm.runpy.run_path(str(gate_dir / "study.py"))
    joint = confirm.SimpleNamespace(**joint)
    r = joint.load("rd_native_spectral_filter/rd_filter.py")
    cfar = joint.load("west_joshi_rd_cfar_baseline/cfar.py")
    ridge, sub, track = (joint.load(f"{p}/study.py") for p in (joint.RIDGE, joint.SUBSPACE, joint.TRACK))
    transfer = joint.load(f"{NARROW}/transfer.py")
    fitted, fit_receipt = confirm.alignment.fit_heads(r, project, data)
    import study_local as local
    model, local_receipt = local.train(data, project)
    settings = read(confirm.LOCAL / "lock.json")["selected"]["all_local"]["cal_recall80"]

    old_lock = read(confirmed / "lock.json")
    assert fit_receipt == old_lock["training"] and local_receipt == old_lock["local_fit"]
    stack_lock = old_lock["bases"]["local"]
    last = stack_lock["methods"]["aligned_global"]["chosen"]
    cuts = dict(original=r.CUT, stacked=stack_lock["frozen_threshold"])
    gate_lock = read(gate_dir / "lock.json")
    gate_values = np.asarray([gate_lock["gate_thresholds"][name] for name, *_ in joint.GATES])
    narrow_src = read(PUBLIC / NARROW / "lock.json")
    narrow_cut = narrow_src["locked_full_veto"]["joshi_k"]["cut"]

    def period(days):
        physical, support = measures(r, cfar, ridge, sub, track, transfer, gate_values,
                                    narrow_cut, data, project, days, joint)
        receipts = {}
        frames = {d: build(confirm, r, cfar, local, project, data, d, fitted, model,
                          settings, last["width"], physical[d], receipts) for d in days}
        return frames, dict(waveforms=support, inherited_features=receipts)

    early, support = period(r.wind["EARLY"])
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    locked = workpoints(r, early, cuts, n, area)
    assert locked["original"]["variants"]["vote1"]["point"] == gate_lock["votes"]["1"]["point"]
    assert locked["original"]["variants"]["narrow"]["point"] == narrow_src["locked_full_veto"]["joshi_k"]["point"]
    assert locked["stacked"]["original_point"] == last["point"]
    lock = folder / "lock.json"
    r.engine.save(lock, dict(bases=locked, thresholds=cuts, prior_width=last["width"],
                            july_support=support, protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                            late_opened_before_lock=False, prior_three_points_exact=True))
    print("July combined decisions:", {k: x["selected"] for k, x in locked.items()}, flush=True)
    if observer is not None:
        observer("calibration", r, cfar, early, cuts, n, area)
    late, support = period(r.wind["LATE"])
    area, n = r.engine.SCOPES["full"]
    evaluation = workpoints(r, late, cuts, n, area, cfar)
    old_point = read(confirmed / "results.json")["arms"]["local"]["aligned_global"]["locked"]["frozen"]
    five_point = read(gate_dir / "results.json")["votes"]["1"]["point"]
    narrow_point = read(PUBLIC / NARROW / "results.json")["results"]["full"]["values"]["joshi_k"]["whole_scope_july_veto"]
    assert evaluation["original"]["variants"]["vote1"]["point"] == five_point
    assert evaluation["original"]["variants"]["narrow"]["point"] == narrow_point
    assert evaluation["stacked"]["original_point"] == old_point
    role_tables = {base: overlaps(r, late, base, cut, n, area) for base, cut in cuts.items()}
    r.engine.save(folder / "results.json", dict(views=evaluation, role_tables=role_tables,
                 chosen={k: x["selected"] for k, x in locked.items()}, lock_sha256=digest(lock),
                 support=support, prior_three_points_exact=True, official_confirmation_scored=False))
    if observer is not None:
        observer("historical", r, cfar, late, cuts, n, area)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / n).exists() != args.verify for n in FILES):
        raise FileExistsError("Check existing evidence files")
    with TemporaryDirectory(prefix="west_existing_gate_stack_", dir=args.data) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        if args.verify:
            checked = {}
            for n in FILES:
                assert (HERE / n).read_bytes() == (output / n).read_bytes(), n
                checked[n] = digest(output / n)
            (HERE / "verification.json").write_text(
                json.dumps(dict(byte_exact=checked, formal_confirmation_scored=False), indent=2) + "\n", encoding="utf8")
        else:
            for n in FILES:
                (output / n).replace(HERE / n)


if __name__ == "__main__":
    main()
