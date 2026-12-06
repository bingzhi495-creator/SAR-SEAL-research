"""Measure same-track support with one or two registered prior looks."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = Path(os.environ.get("SAR_RD_PUBLIC", HERE.parent))
DAYS = ("20200824", "20200910")
CAP = 220 << 20
SCOPES = {"three": (0, 1, 2), "two_earlier": (0, 1), "two_later": (0, 2)}


def measure_same(diagnose, profiles):
    """The old peak anchors, using the support of just the supplied views."""
    offsets = diagnose["sampling_offsets"]()
    disk, ring, positions, rotations, lookup = diagnose["layout"](offsets)
    rotation = rotations[2]
    valid = np.isfinite(profiles).all(axis=0)
    in_disk = valid[:, disk]
    common = in_disk & in_disk[:, rotation]
    background = valid[:, ring]
    ready = (common.mean(axis=1) >= .90) & (background.mean(axis=1) >= .90) & common[:, 0]
    results = {arm: np.full((len(ready), 3), np.nan) for arm in ("real", "rotated")}
    if not ready.any():
        return ready, results

    available = profiles[:, ready]
    center = np.nanmedian(np.where(background[ready][None], available[:, :, ring], np.nan), axis=2)
    grid = np.where(common[ready][None], available[:, :, disk] - center[:, :, None], -np.inf)
    local_maximum = diagnose["local_max"]
    current = local_maximum(grid[0], lookup)
    discover = local_maximum(grid[1], lookup)
    confirmed = local_maximum(grid[-1], lookup)
    rotated = local_maximum(grid[-1][:, rotation], lookup)
    row = np.arange(len(current))
    anchor = np.where(common[ready], discover, -np.inf).argmax(axis=1)
    gate = np.clip(1 - (current.max(axis=1) - current[row, anchor]) / 6, 0, 1)
    displacement = np.linalg.norm(positions[anchor], axis=1) * 2
    for name, signal in (("real", confirmed), ("rotated", rotated)):
        confidence = np.minimum(discover[row, anchor], signal[row, anchor])
        results[name][ready] = np.column_stack((confidence, gate, displacement))
    return ready, results


def withdrawal(ready, values, scores, threshold):
    confidence, gate, _ = values.T
    hard = ready & (confidence >= 8) & (gate > 0)
    penalty = np.where(hard, np.clip((confidence - 8) / 8, 0, 1) * gate, 0.)
    soft = (scores - penalty) < threshold
    assert not np.any(soft & ~hard)
    return {"hard": hard, "soft": soft}


def score_scenarios(scene, indices, profiles, diagnose, short_flags, previous, prior, compare):
    rank, threshold, denominator, area = scene["scoring"]
    role_counts = prior["count"]
    outcomes, penalties, results = {}, {}, {}
    for name, views in SCOPES.items():
        ledger = {}
        for day in DAYS:
            frame = scene[day]
            selected = indices[day]
            role = frame["role"][selected]
            ready, observations = measure_same(diagnose, profiles[day][list(views)])
            ledger[day] = {"common": role_counts(role, ready)}
            for branch, signal in observations.items():
                retained = withdrawal(ready, signal, frame["calls"][selected, 0], threshold)
                outcomes[name, day, branch] = retained
                confidence, gate, _ = signal.T
                penalties[name, day, branch] = np.nan_to_num(
                    np.clip((confidence - 8) / 8, 0, 1) * gate, nan=0.)
                ledger[day][branch] = {mode: role_counts(role, mask) for mode, mask in retained.items()}
            real = outcomes[name, day, "real"]["hard"]
            rotated = outcomes[name, day, "rotated"]["hard"]
            ledger[day]["overlap"] = {"both": role_counts(role, real & rotated),
                "only_real": role_counts(role, real & ~rotated), "only_rotated": role_counts(role, rotated & ~real)}
            ledger[day]["previous_five_view_real_equal"] = ledger[day]["real"] == previous["by_day"][day]["same"]
        results[name] = {"by_day": ledger, "scored": {}}
        for branch in ("real", "rotated"):
            results[name]["scored"][branch] = {}
            for mode in ("hard", "soft"):
                results[name]["scored"][branch][mode] = {}
                for short in ("none", *short_flags[DAYS[0]]):
                    marks = {}
                    for day in DAYS:
                        frame = scene[day]
                        remove = np.zeros(len(frame["calls"]), dtype=bool)
                        remove[indices[day]] = outcomes[name, day, branch][mode]
                        if short != "none":
                            assert not short_flags[day][short][indices[day]].any()
                            remove |= short_flags[day][short]
                        calls = frame["calls"].copy()
                        if mode == "soft":
                            calls[indices[day], 0] -= penalties[name, day, branch]
                        marks[day] = frame["graph"].mark(calls[~remove])
                    point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), threshold, denominator, area)
                    identity = {d: compare(scene[d]["marks"], m) for d, m in marks.items()}
                    outcome = dict(point=point, identity=identity)
                    if branch == "real":
                        outcome["previous_five_view_same_equal"] = (
                            dict(point=point, identity=identity) == previous["scored"]["same"][mode][short])
                    results[name]["scored"][branch][mode][short] = outcome
    return results


def main(project, data, archive, output):
    def load(relative):
        return runpy.run_path(str(PUBLIC / relative))

    prior = load("west_mixed_spectral_frozen/study.py")
    relative = load("west_mixed_relative_doppler/study.py")
    short = load("west_mixed_32x17_spectral/study.py")
    model = load("west_mixed_32x17_spectral/model.py")
    overlap = load("west_mixed_cross_track_short_overlap/study.py")
    track = load("west_mixed_exact_cross_track_replay/measure_replay.py")
    parent = load("west_mixed_cross_track_missing_32/study.py")
    compare = load("west_residual_coherence/study.py")["compare"]
    old = prior["read"](PUBLIC / "west_mixed_32x17_spectral/results.json")
    previous = prior["read"](PUBLIC / "west_mixed_cross_track_missing_32/results.json")
    history, scene, native, api, diagnose = parent["replay_existing"](relative, project, data)
    models, fit = model["predictions"](project, data)
    assert fit == prior["read"](PUBLIC / "west_mixed_32x17_spectral/training.json")
    with patch.dict(relative["stream"].__globals__, {"process_chip": short["process_chip"]}):
        waves = relative["stream"](project, data, scene, native, api)
    assert waves == old["public_waveform_read"]
    flags = overlap["short_reject"](scene, short, model, models, old)
    indices = {d: np.flatnonzero(~short["scopes"](scene[d])["all_32"]) for d in DAYS}
    assert [len(indices[d]) for d in DAYS] == [7, 32]
    cls = track["BoundedRead"]

    def report(reader, stage):
        prior["save"](output / "read_budget.json", dict(status=stage, total_cap_bytes=CAP,
            accounted_public_bytes=reader.spent, inherited_public_coherence_bytes=reader.prior_bytes,
            reader_plans_and_receipts=reader.records, caches_written=False, formal_confirmation_scored=False))

    with patch.object(cls, "report", report), patch.dict(cls.measure.__globals__, {"SCIENTIFIC_CAP": CAP}):
        reader = cls(track["import_sampler"](), archive, history["coherence_public_bytes"])
        requests = []
        for day in DAYS:
            frame = scene[day]
            assets = track["historical_groups"](reader.sampler, diagnose, day)
            for view, group in zip(diagnose["VIEWS"], assets, strict=True):
                requests.append((f"{day}_{view}", group, frame["zone"], frame["points"][indices[day]]))
        pixels = reader.measure(requests)

    profiles = {d: np.stack(pixels[i*3:(i+1)*3]) for i, d in enumerate(DAYS)}
    results = score_scenarios(scene, indices, profiles, diagnose, flags, previous, prior, compare)
    report(reader, "scored_registered_looks")
    previous_budget = prior["read"](PUBLIC / "west_mixed_cross_track_missing_32/read_budget.json")
    obj = dict(parent=old["baseline"], scenarios=results, previous_public_bytes=previous_budget["accounted_public_bytes"],
               current_public_bytes=reader.spent, open_sar_waveform_read=waves, formal_confirmation_scored=False,
               total_candidates=359, protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
               read_budget_sha256=sha256((output / "read_budget.json").read_bytes()).hexdigest())
    prior["save"](output / "results.json", obj)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("project", "data", "public_vh_archive", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    main(a.project.resolve(), a.data.resolve(), a.public_vh_archive.resolve(), a.output.resolve())
