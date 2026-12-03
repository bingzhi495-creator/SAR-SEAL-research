"""Keep each date's original RD score counts and test a new ordering."""
import argparse
import json
import os
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CONDITION = PUBLIC / "west_score_conditional_normalization"
RELEASED_LOCK = CONDITION / "lock.json"
WIDTHS = (0., .25, .5, 1.)
ARMS = {
    "original": None,
    "scene_conditional": "scene_conditional",
    "pooled_conditional": "pooled_conditional",
    "wrong_bucket": "wrong_bucket",
    "tile_conditional": "scene_conditional",
}
TILE = 512


def assign_original_values(raw, wanted, valid, groups):
    """Keep the same floating-point multiset in every group."""
    assigned = raw.copy()
    if not np.isfinite(raw).all() or not np.isfinite(wanted[valid]).all():
        raise ValueError("required ranking values are missing")
    _, cluster = np.unique(groups, axis=0, return_inverse=True)
    for group in np.unique(cluster[valid]):
        ids = np.flatnonzero(valid & (cluster == group))
        priority = np.lexsort((ids, raw[ids], wanted[ids]))
        slots = np.sort(raw[ids], kind="stable")
        assigned[ids[priority]] = slots
        np.testing.assert_array_equal(np.sort(assigned[ids]), slots)
    np.testing.assert_array_equal(assigned[~valid], raw[~valid])
    return assigned


def apply_to_subset(full, sub, full_values):
    lookup = {tuple(row[1:]): i for i, row in enumerate(full)}
    if len(lookup) != len(full):
        raise ValueError("duplicate full candidate coordinates")
    join = np.asarray([lookup.get(tuple(row[1:]), -1) for row in sub], dtype=int)
    shares = join >= 0
    np.testing.assert_array_equal(full[join[shares]], sub[shares])
    values = sub[:, 0].copy()
    values[shares] = full_values[join[shares]]
    return values, int(shares.sum())


def allocate(frame, arm, width):
    _, matrix, score = frame
    raw = matrix.calls[:, 0]
    if width == 0:
        return raw.copy()
    groups = matrix.calls[:, 1:].astype(int) // TILE if arm == "tile_conditional" else np.zeros((len(raw), 1), int)
    adjusted = raw + width * np.tanh(score[ARMS[arm]])
    return assign_original_values(raw, adjusted, matrix.valid, groups)


def variants(frames):
    return {arm: {w: {d: allocate(row, arm, w) for d, row in frames.items()}
                  for w in ((0.,) if arm == "original" else WIDTHS)}
            for arm in ARMS}


def mark_all(r, frames, assigned):
    marked = {}
    for d, (graph, m, _) in frames.items():
        calls = m.calls.copy()
        calls[:, 0] = assigned[d]
        marked[d] = graph.mark(calls)
    return r.engine.rank_inputs(marked)


def proposal_counts(rows, cutoff):
    return {d: sum(mark[0] >= cutoff for mark in tags) for d, tags in rows.items()}


def calibrate(r, con, frames):
    api = r.engine.earlier_score
    ships, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    all_values = variants(frames)
    reference = mark_all(r, frames, all_values["original"][0.])
    base = api.snapshot(reference, r.CUT, ships, area)
    target = {d: base["days"][d]["tp"] for d in con.EARLY}
    assert list(target.values()) == [22, 49]
    volume = proposal_counts(reference, r.CUT)
    arms = {}
    for arm, group in all_values.items():
        trials = []
        for width, assigned in group.items():
            ranked = mark_all(r, frames, assigned)
            assert proposal_counts(ranked, r.CUT) == volume
            high = api.snapshot(ranked, r.CUT, ships, area)
            passes = all(high["days"][d]["tp"] >= n for d, n in target.items())
            strict = api.summarize(ranked, ships, area)["area_precision90"]
            trials.append({"width": width, "meets_each_July_recall": passes, "at_original_high": high,
                           "strict": api.snapshot(ranked, strict, ships, area)})
        high = min((x for x in trials if x["meets_each_July_recall"]),
                   key=lambda x: (x["at_original_high"]["fp"], x["width"]))
        strict = min((x for x in trials if x["strict"] is not None),
                     key=lambda x: (-x["strict"]["tp"], x["strict"]["fp"], x["width"]), default=None)
        arms[arm] = {
            "high": {"width": high["width"], "cutoff": r.CUT},
            "strict": None if strict is None else {"width": strict["width"], "cutoff": strict["strict"]["threshold"]},
            "trials": trials,
        }
    return {"arms": arms, "early_per_date_high_target": target, "early_proposal_volume": volume,
            "formal_confirmation_scored": False, "late_references_read_before_lock": False}


def evaluate(r, cfar, frames, assigned, original_strict, lock, n, area, exact_volume):
    api = r.engine.earlier_score
    reference = mark_all(r, frames, assigned["original"][0.])
    compare = {}
    volumes = proposal_counts(reference, r.CUT)
    for arm, choices in lock["arms"].items():
        selected = {"high": choices["high"], "strict": choices["strict"]}
        for w in ((0.,) if arm == "original" else (.25, .5)):
            selected[f"fixed_{w}"] = {"width": w, "cutoff": r.CUT}
        compare[arm] = {}
        for mode, picked in selected.items():
            if picked is None:
                continue
            rows = mark_all(r, frames, assigned[arm][picked["width"]])
            cutoff = picked["cutoff"]
            count = proposal_counts(rows, cutoff)
            if exact_volume:
                assert count == proposal_counts(reference, cutoff)
            ap, same = cfar.prefix_metrics(rows, ceil(.8*n))
            archive = api.summarize(rows, n, area)
            observed = api.snapshot(rows, cutoff, n, area)
            compare[arm][mode] = {
                "width": picked["width"],
                "point": observed,
                "total_selected_by_date": count,
                "at_original_July_strict_cut": api.snapshot(rows, original_strict, n, area),
                "same80": api.snapshot(rows, same, n, area),
                "best_at_area_budget": api.snapshot(rows, archive["area"], n, area),
                "best_at_area_and_precision90": api.snapshot(rows, archive["area_precision90"], n, area),
                "ap": ap,
            }
    return {"original_high_proposal_volume": volumes, "methods": compare, "exact_volume_preserved": exact_volume,
            "reference_ships": n, "area_km2": area, "area_extra_budget": int(area//1000)}


def run(project, data, out):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    con = SimpleNamespace(**runpy.run_path(str(CONDITION / "condition.py")))
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    models, stats, pooled, training, fitted = con.fit(r.engine, project, data)
    assert fitted == json.loads(RELEASED_LOCK.read_bytes())["training"]

    def frame(d, s, m, norm):
        return con.make_frame(r, cfar, data, project, d, s, m, norm, pooled, models)

    calibration = {d: con.load_matrix(r.engine, data, project, d, "full") for d in con.EARLY}
    for d, matrix in calibration.items():
        positions = set(map(tuple, training[d].calls[:, 1:]))
        assert positions.isdisjoint(map(tuple, matrix.calls[:, 1:]))
    early = {d: frame(d, "full", m, stats[d]) for d, m in calibration.items()}
    lock = calibrate(r, con, early)
    lock.update(training=fitted, protocol_sha256=con.digest(HERE / "PROTOCOL_ZH.md"),
                source_training_lock_sha256=con.digest(RELEASED_LOCK))
    locked = out / "lock.json"
    r.engine.save(locked, lock)
    print("Frozen July, with original selected volume on both dates.", flush=True)

    original_strict = lock["arms"]["original"]["strict"]["cutoff"]
    measured = {d: con.load_matrix(r.engine, data, project, d, "full") for d in con.LATE}
    late_stats = {d: con.describe(m) for d, m in measured.items()}
    late = {d: frame(d, "full", measured[d], late_stats[d]) for d in con.LATE}
    full_values = variants(late)
    for arm_table in full_values.values():
        for group in arm_table.values():
            for d, values in group.items():
                np.testing.assert_array_equal(np.sort(values), np.sort(measured[d].calls[:, 0]))
    report = {}
    area, n = r.engine.SCOPES["full"]
    report["full"] = evaluate(r, cfar, late, full_values, original_strict, lock, n, area, True)
    assert report["full"]["methods"]["original"]["high"]["point"]["tp"] == 136
    assert report["full"]["methods"]["original"]["high"]["point"]["fp"] == 631
    assert report["full"]["methods"]["original"]["high"]["same80"]["fp"] == 370

    subset = {d: con.load_matrix(r.engine, data, project, d, "sub") for d in con.LATE}
    sub_frames = {d: frame(d, "sub", subset[d], late_stats[d]) for d in con.LATE}
    sub_shared = {}
    subset_values = {}
    for arm, table in full_values.items():
        subset_values[arm] = {}
        for w, by_day in table.items():
            subset_values[arm][w] = {}
            for d, value in by_day.items():
                shifted, copied = apply_to_subset(measured[d].calls, subset[d].calls, value)
                assert sub_shared.setdefault(d, copied) == copied
                subset_values[arm][w][d] = shifted
    area, n = r.engine.SCOPES["sub"]
    report["sub"] = evaluate(r, cfar, sub_frames, subset_values, original_strict, lock, n, area, False)
    report["sub"]["proposal_overlap_with_full"] = {d: {"sub_only": len(subset[d].calls) - n, "in_full": n}
                                                   for d, n in sub_shared.items()}
    r.engine.save(out / "results.json", {"scopes": report, "lock_sha256": con.digest(locked),
                                        "formal_confirmation_scored": False})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="verify_rd_transport_") as directory:
            out = Path(directory)
            run(args.project, args.data, out)
            names = ("lock.json", "results.json")
            assert all((out / n).read_bytes() == (HERE / n).read_bytes() for n in names)
        import hashlib
        verify = {"byte_exact": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in names},
                  "formal_confirmation_scored": False}
        (HERE / "verification.json").write_text(json.dumps(verify, indent=2) + "\n", encoding="utf8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
