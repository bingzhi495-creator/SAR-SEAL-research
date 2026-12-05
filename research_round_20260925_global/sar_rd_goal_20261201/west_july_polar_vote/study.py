"""Compare real and counterfactual two-source agreement on short-window proposals."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "west_july_shortlist_local_rd"
spec = spec_from_file_location("preexisting_blind_shortlist", SOURCE / "study.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
prior = previous.prior

ARMS = ("real_single_union", "displaced_union")
RADII = (60, 120)
SHIFT_CELLS = 12
METHODS = ("old_rank", "pool3_full_frequency", *(
    f"{method}_{radius}" for radius in RADII
    for method in ("both_sources", "either_source", "offset_control", "both_plus_power")))


def local_best(source, centers, radius):
    """Look up the best normalized input rank among neighbors of each center."""
    ordered = prior.ordered(source)
    if not len(ordered):
        return np.zeros(len(centers))
    neighbors = cKDTree(ordered[:, 1:]).query_ball_point(centers, radius)
    return np.fromiter((1 - min(ids) / len(ordered) if ids else 0. for ids in neighbors), dtype=float)


def rank_fraction(values):
    return (rankdata(values, method="average") - .5) / len(values)


def method_values(source, centers, power, radius):
    draw = [local_best(rows, centers, radius / 20.) for rows in source]
    shift = np.array([0., SHIFT_CELLS])
    moved = (local_best(source[1], centers - shift, radius / 20.)
             + local_best(source[1], centers + shift, radius / 20.)) * .5
    joint = np.minimum(*draw)
    fusion = .5 * (rank_fraction(joint) + rank_fraction(power))
    return dict(both_sources=joint, either_source=np.maximum(*draw),
                offset_control=np.minimum(draw[0], moved), both_plus_power=fusion)


def displaced_sources(r, data, day, baseline, cut):
    """Use the same original near-side cut before any source-specific ranking."""
    with np.load(r.engine.audit.ordinary(data / prior.SOURCE.name / f"{day}_calls.npz"),
                 allow_pickle=False) as archive:
        sources = [archive[name] for name in ("wrong", "wrong_far")]
    old = cKDTree(baseline[:, 1:])
    high = cKDTree(baseline[baseline[:, 0] >= cut, 1:])
    return [rows[(old.query(rows[:, 1:])[0] <= prior.OFF_GRID)
                 & (high.query(rows[:, 1:])[0] > prior.OFF_GRID)] for rows in sources]


def prepare(r, project, data, day, upstream):
    packed, readings = {}, {}

    def capture_prior(*args, **kwargs):
        result = base_prepare(*args, **kwargs)
        packed["lanes"] = result[1]
        return result

    def capture_frequencies(waves):
        output = base_power(waves)
        readings["full_pool"] = output[:, -1]
        return output

    base_prepare = prior.prepare
    base_power = previous.local_scores
    with patch.object(prior, "prepare", capture_prior):
        with patch.object(previous, "local_scores", capture_frequencies):
            raw, archive, measured, prior_rank, digest = base_new_prepare(r, project, data, day, upstream)
    old = prior.read(SOURCE / "lock.json")
    if digest != old["by_day"][day]:
        raise ValueError("The original native signal coverage or ranking changed")
    sources = packed["lanes"][previous.LANE]
    family = {"real_single_union": (sources["vh_copy"], sources["vv_copy"]),
              "displaced_union": displaced_sources(r, data, day, raw, upstream["original_cutoffs"]["raw_high"])}
    for name, pair in family.items():
        np.testing.assert_array_equal(prior.combine(*pair), archive[name])

    all_positions = prior.unique(np.vstack(tuple(archive.values())))[:, 1:]
    complete = set(map(tuple, np.vstack(tuple(measured.values()))[:, 1:]))
    order = [tuple(row) for row in all_positions if tuple(row) in complete]
    if len(order) != len(readings["full_pool"]):
        raise ValueError("Full frequency readout and exact position order changed")
    values = dict(zip(order, readings["full_pool"], strict=True))
    variants, receipts = {}, {}
    for arm in ARMS:
        points = measured[arm][:, 1:]
        power = np.array([values[tuple(p)] for p in points])
        variants[arm] = {name: prior_rank[arm][name] for name in ("old_rank", "pool3_full_frequency")}
        receipts[arm] = {}
        for radius in RADII:
            features = method_values(family[arm], points, power, radius)
            receipts[arm][str(radius)] = dict(
                measured_with_both=int(np.count_nonzero(features["both_sources"])),
                measured_with_shifted_both=int(np.count_nonzero(features["offset_control"])))
            for mode, score in features.items():
                name = f"{mode}_{radius}"
                ranked = prior.ordered(np.column_stack((score, points)))
                variants[arm][name] = prior.spread(ranked, max(previous.BUDGETS))
        if any(len(q) != max(previous.BUDGETS) for q in variants[arm].values()):
            raise ValueError("Unequal added query budget")
    details = dict(measured_unique=digest["verified_short_windows"],
                   coverage=receipts,
                   ranked_lists={arm: {name: previous.list_fingerprint(rows) for name, rows in v.items()}
                                 for arm, v in variants.items()})
    return raw, {arm: archive[arm] for arm in ARMS}, {arm: measured[arm] for arm in ARMS}, variants, details


base_new_prepare = previous.prepare


def run(project, data, result):
    import os
    import runpy
    import sys
    from types import SimpleNamespace

    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(prior.PUBLIC / "rd_native_spectral_filter" / "rd_filter.py")))
    upstream = prior.read(previous.PARENT / "lock.json")
    packs = {day: prepare(r, project, data, day, upstream) for day in prior.DAYS}
    lock = result / "lock.json"
    prior.write(lock, dict(protocol_sha256=prior.sha(HERE / "PROTOCOL_ZH.md"),
                           source_lock_sha256=prior.sha(SOURCE / "lock.json"),
                           by_day={day: pack[-1] for day, pack in packs.items()},
                           labels_read_before_lock=False, formal_confirmation_scored=False))
    print("Shortlist commitment before historical reference scoring.", flush=True)
    with patch.multiple(previous, ARMS=ARMS, METHODS=METHODS):
        by_day = {day: previous.score_day(r, project, data, day, pack, upstream["original_cutoffs"])
                  for day, pack in packs.items()}
        stats = previous.aggregate(by_day, packs)
    old = prior.read(SOURCE / "results.json")
    for arm in ARMS:
        for name in ("old_rank", "pool3_full_frequency"):
            if stats[arm][name] != old["budgets_and_roles"][arm][name]:
                raise ValueError(f"The original benchmark moved for {arm}/{name}")
    for arm, scores in stats.items():
        print(arm, {m: {q: v["raw_high"][q]["added_roles"] for q in ("1", "12", "32", "64")}
                    for m, v in scores.items()}, flush=True)
    prior.write(result / "results.json", dict(
        lock_sha256=prior.sha(lock), reference_ships=88, area_km2=1230.6768,
        by_day=by_day, budgets_and_roles=stats,
        preserved_old_controls=True, formal_confirmation_scored=False,
        new_model_training_executed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in names):
        raise ValueError("Run --verify only after the original receipts exist")
    with TemporaryDirectory(prefix="west_polar_vote_", dir=args.data) as path:
        scratch = Path(path)
        run(args.project, args.data, scratch)
        if args.verify:
            if any((HERE / name).read_bytes() != (scratch / name).read_bytes() for name in names):
                raise ValueError("Independent replay differs")
            prior.write(HERE / "verification.json", dict(
                byte_exact={name: prior.sha(scratch / name) for name in names},
                formal_confirmation_scored=False))
        else:
            for name in names:
                (scratch / name).replace(HERE / name)


if __name__ == "__main__":
    main()
