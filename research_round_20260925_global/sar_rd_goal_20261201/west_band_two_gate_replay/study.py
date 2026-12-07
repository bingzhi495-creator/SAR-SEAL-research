"""Calibrate two simple physical decision gates in July and replay them blind."""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
DELTA = (0., .25, .5, .75, 1.)
LEVELS = ("-inf", .1, .25, .5, .75, .9, "inf")
ARMS = ("flat", "surface", "opposite")


def digest(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, record):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def details(model, picked):
    rank = model.rank(picked[model.ship_idx])
    repeat = int(picked[model.ship_idx].sum()) - rank
    known = int((picked & (model.role == "explicit_nonship")).sum())
    unmatched = int((picked & (model.role == "unmatched")).sum())
    ignored = int((picked & (model.role == "ignored")).sum())
    if int(picked.sum()) != rank + repeat + known + unmatched + ignored:
        raise ValueError("Candidate roles do not close")
    return dict(matched=rank, known_nonship=known, unmatched=unmatched, repeated=repeat,
                ignored=ignored, counted_extra=known+unmatched+repeat)


def decide(model, values, cut, upper_gate, lower_gate):
    above = model.score >= cut
    if values is None:
        return above, dict(supported_band=0, suppressed=0, added=0)
    support = np.isfinite(values)
    protect = model.score - 1 >= cut
    reachable = model.score + 1 >= cut
    removable = above & ~protect & support
    addable = ~above & reachable & support
    remove = removable & (values < float(upper_gate))
    add = addable & (values >= float(lower_gate))
    picked = (above & ~remove) | add
    return picked, dict(supported_band=int((removable | addable).sum()),
                        suppressed=int(remove.sum()), added=int(add.sum()))


def apply(model, values, cut, upper_gate, lower_gate):
    picked, receipt = decide(model, values, cut, upper_gate, lower_gate)
    return details(model, picked) | receipt


def measurements(surface, r, data, day, calls, scope, available):
    arrays = np.full((len(calls), len(ARMS)), np.nan)
    compact, _ = surface.extract(r, data, day, calls[available], scope)
    flat = compact[:, 1:3]
    arrays[available] = np.column_stack((flat.min(1), (flat + compact[:, 4:6]).min(1),
                                         (flat + compact[:, 6:8]).min(1)))
    np.testing.assert_array_equal(np.isfinite(arrays).all(1), np.isfinite(arrays).any(1))
    return arrays


def area_frames(src, project, data, days, cut, plans=None):
    first = plans is None
    frames, readout = {}, {}
    for day in days:
        calls = src.r.engine.original(data, day, "full")
        stroke = digest(np.asarray(calls, dtype="<f8").tobytes())
        if stroke != src.anchor["candidate_sha256"][f"{day}/full"]:
            raise ValueError(f"Candidate identity changed {day}")
        needed = (np.ones(len(calls), dtype=bool) if first else
                  np.logical_or.reduce([(calls[:, 0] + 1 >= plan["cut"]) &
                                        (calls[:, 0] - 1 < plan["cut"])
                                        for arm, plan in plans.items() if arm in ARMS]))
        values = measurements(src.surface, src.r, data, day, calls, "cal" if first else "full", needed)
        _, edges, role = src.edit.scene_data(src.cfar, src.r, data, project, day, "full", calls)
        model = src.edit.Chamber(calls[:, 0], edges, role, needed, cut)
        frames[day] = model, values
        readout[day] = dict(candidates=len(calls), candidate_sha256=stroke, reference_ships=edges.shape[1],
                            physically_queried=int(needed.sum()), supported_common=int(np.isfinite(values).all(1).sum()))
        print(day, readout[day], flush=True)
    return frames, readout


def score(frames, arm, plan):
    column = ARMS.index(arm) if arm in ARMS else None
    return {day: apply(model, features[:, column] if column is not None else None,
                       plan["cut"], plan.get("upper_gate"), plan.get("lower_gate"))
            for day, (model, features) in frames.items()}


def pair_diagnostic(frames, plans):
    out = {}
    for day, (model, features) in frames.items():
        old, _ = decide(model, None, plans["original_fixed"]["cut"], None, None)
        comparison = {}
        decisions = {}
        for col, arm in enumerate(ARMS):
            plan = plans[arm]
            values = features[:, col]
            picked, _ = decide(model, values, plan["cut"], plan["upper_gate"], plan["lower_gate"])
            no_feature, _ = decide(model, values, plan["cut"], "-inf", "-inf")
            decisions[arm] = picked
            comparison[arm] = dict(
                no_physical_filter_all_accessible_lower_band_added=details(model, no_feature),
                compared_to_original={
                    "added": details(model, picked & ~old),
                    "removed": details(model, old & ~picked),
                    "removed_without_physical_filter": details(model, old & ~no_feature),
                },
                compared_to_same_band_without_physical_filter={
                    "added": details(model, picked & ~no_feature),
                    "removed": details(model, no_feature & ~picked),
                },
            )
        out[day] = dict(roles=comparison,
                        decision_disagreement_vs_surface={arm: int((mask != decisions["surface"]).sum())
                                                          for arm, mask in decisions.items()})
    return out


def select(early, cut):
    fixed = dict(cut=cut)
    baseline = score(early, "original", fixed)
    expected = {key: record["matched"] for key, record in baseline.items()}
    assert tuple(expected.values()) == (22, 49)
    conditions = {}
    results = {}
    searching = {}
    for arm in ("original", *ARMS):
        candidates = []
        feasible = 0
        if arm == "original":
            gates = [(None, None)]
        else:
            col = ARMS.index(arm)
            values = np.concatenate([matrix[:, col][np.isfinite(matrix[:, col])] for _, matrix in early.values()])
            numerical = np.quantile(values, LEVELS[1:-1]).tolist()
            gates = list(product((LEVELS[0], *numerical, LEVELS[-1]), repeat=2))
        for shift, (upper, lower) in product(DELTA, gates):
            trial = dict(cut=cut+shift, upper_gate=upper, lower_gate=lower)
            result = score(early, arm, trial)
            if any(result[day]["matched"] < target for day, target in expected.items()):
                continue
            feasible += 1
            objective = (sum(v["counted_extra"] for v in result.values()),
                         sum(v["known_nonship"] for v in result.values()),
                         sum(v["suppressed"] + v["added"] for v in result.values()),
                         trial["cut"], float(upper) if upper is not None else 0.,
                         float(lower) if lower is not None else 0.)
            candidates.append((objective, trial, result))
        _, conditions[arm], results[arm] = min(candidates, key=lambda plan: plan[0])
        searching[arm] = dict(total=len(DELTA)*len(gates), feasible=feasible)
        print("Locked", arm, conditions[arm], flush=True)
    return {"original_fixed": fixed, **conditions}, {"original_fixed": baseline, **results}, searching


def run(project, data, lock_file, result_file, pair_file):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / d) for d in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    files = dict(r="rd_native_spectral_filter/rd_filter.py", cfar="west_joshi_rd_cfar_baseline/cfar.py",
                 surface="west_ground_background_surface/study.py", edit="west_residual_edit_budget/study.py")
    src = SimpleNamespace(**{k: SimpleNamespace(**runpy.run_path(str(PUBLIC / name))) for k, name in files.items()},
                          anchor=read(PUBLIC / "west_annotation_priority" / "lock.json"))
    cut = src.anchor["high_score_threshold"]
    early, support = area_frames(src, project, data, EARLY, cut)
    lock, calibration, searched = select(early, cut)
    write(lock_file, dict(plans=lock, calibration=calibration, searched=searched, early_support=support,
                          protocol_sha256=digest((HERE / "PROTOCOL_ZH.md").read_bytes()),
                          source_sha256={k: digest((PUBLIC / name).read_bytes()) for k, name in files.items()},
                          late_opened_before_lock=False))
    fixed = read(lock_file)["plans"]
    late, support = area_frames(src, project, data, LATE, cut, fixed)
    replay = {arm: score(late, arm, plan) for arm, plan in fixed.items()}
    assert sum(v["matched"] for v in replay["original_fixed"].values()) == 136
    assert sum(v["counted_extra"] for v in replay["original_fixed"].values()) == 631
    write(result_file, dict(late_replay=replay, late_support=support, late_reference=165, area_km2=3207.8956,
                            formal_scored_area_km2=0, network_bytes=0,
                            lock_sha256=digest(lock_file.read_bytes())))
    if pair_file is not None:
        write(pair_file, dict(by_day=pair_diagnostic(late, fixed),
                              lock_sha256=digest(lock_file.read_bytes())))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("project", type=Path)
    arg.add_argument("data", type=Path)
    arg.add_argument("lock", type=Path)
    arg.add_argument("result", type=Path)
    arg.add_argument("--pair", type=Path)
    args = arg.parse_args()
    run(args.project, args.data, args.lock, args.result, args.pair)


if __name__ == "__main__":
    main()
