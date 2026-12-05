"""Replay exact Norway proposal ranks before and after the published suppression."""
import argparse
from functools import cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import chain
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / "norway_rd_postscore_fusion"
spec = spec_from_file_location("norway_score_fusion", SOURCE / "study.py")
fusion = module_from_spec(spec)
spec.loader.exec_module(fusion)
FILES = ("lock.json", "results.json")
RADII = (120, 200, 240)


def rank_order(rows):
    return sorted(rows, key=lambda row: (-row[1], *row[2:6]))


def geometry_key(row):
    return int(row[2]), float(row[-2]), float(row[-1])


def unique_rank(rows):
    seen = set()
    ranked = []
    for row in rank_order(rows):
        key = geometry_key(row)
        if key not in seen:
            ranked.append(row)
            seen.add(key)
    return ranked


def array(rows):
    return np.asarray([row[1:] for row in rows], dtype="<f8").reshape(-1, 7)


def points(rows):
    return rows[:, [1, 5, 6]]


def linear_first(rows, references, radius):
    """Keep feasible subsets of the four reference ships after each prefix."""
    possible = {0}
    first = [None] * len(references)
    owners = tuple(references.values())
    for rank, (g, x, y) in enumerate(points(rows), 1):
        edges = [1 << i for i, positions in enumerate(owners)
                 if g in positions and np.linalg.norm(np.array([x, y]) - positions[g]) <= radius]
        feasible = {used | bit for bit in edges for used in possible if not used & bit}
        if feasible:
            possible.update(feasible)
            size = max(used.bit_count() for used in possible)
            for j in range(size):
                if first[j] is None:
                    first[j] = rank
            if size == len(first):
                break
    return first


def first_possible(rows, references, radius, associate):
    x = points(rows)

    @cache
    def n_at(length):
        return len(associate(x[:length], references, radius)[0])

    maximum = n_at(len(rows))
    first = [None] * len(references)
    for k in range(1, maximum + 1):
        left, right = 1, len(rows)
        while left < right:
            mid = (left + right) // 2
            if n_at(mid) >= k:
                right = mid
            else:
                left = mid + 1
        assert n_at(left) >= k and n_at(left-1) < k
        first[k-1] = left
    if radius == 200 and first != linear_first(rows, references, radius):
        raise ValueError("The two independent prefix computations disagree.")
    score = rows[:, 0]
    with_ties = [None if k is None else int(np.searchsorted(-score, -score[k-1], side="right"))
                 for k in first]
    return dict(first_prefix=first, first_complete_tie_prefix=with_ties, all_matches=maximum,
                matched_in_first6=n_at(6), matched_in_first32=n_at(32),
                matched_at_z4=n_at(int(np.count_nonzero(score >= 4.))))


def checked_order(output, alarms, peaks, names, base):
    from search import suppress

    lock_path = output / "lock.json"
    lock = base.read(lock_path)
    original = base.read(SOURCE / "lock.json")
    for key in ("area_km2", "groups", "scores", "ordered_alarm_sha256"):
        assert lock[key] == original[key], f"Prior score-fusion output changed: {key}"
    ranks, retained, original_rankings = {}, {}, {}
    for name in names:
        arm = f"classical_{name}"
        rows = rank_order(peaks[arm])
        kept = suppress(rows)
        assert len(rows) == lock["scores"][arm]["local_peaks"]
        assert len(kept) == lock["scores"][arm]["after_nms"]
        inputs = dict(low=kept[:6], medium=kept[:32], z4=[row for row in kept if row[1] >= 4])
        for setting, selection in inputs.items():
            np.testing.assert_array_equal(array(selection)[:, [1, 0, 5, 6]], alarms[f"{arm}__{setting}"])
        ranks[arm] = dict(before_nms=array(rows), after_nms=array(kept))
        retained[arm] = {geometry_key(row) for row in kept}
        original_rankings[arm] = rows
    whole = unique_rank(chain.from_iterable(original_rankings.values()))
    individually_survives = set().union(*retained.values())
    survivors = [row for row in whole if geometry_key(row) in individually_survives]
    ranks["union_all_arms"] = dict(before_nms=array(whole), after_independent_nms=array(survivors),
                                   after_joint_nms=array(suppress(whole)))
    summaries = {}
    for group, variants in ranks.items():
        summaries[group] = {}
        for key, rows in variants.items():
            assert np.all(np.diff(rows[:, 0]) <= 0)
            summaries[group][key] = dict(rank_size=len(rows),
                                         ranked_proposal_sha256=sha256(rows.tobytes()).hexdigest())
    lock["full_rankings"] = summaries
    lock["original_18_alarm_lists_verified"] = True
    base.save(lock_path, lock)
    return ranks


def assess(project, data, output, alarms, peaks, names, base):
    ranks = checked_order(output, alarms, peaks, names, base)
    print("All pre/post-suppression orders locked, original 18 lists reproduced.", flush=True)
    sys.path[:0] = [str(PUBLIC / "norway_focused_cnn"), str(PUBLIC / "north_atlantic_source_check")]
    from extended_reference import fetch
    from associate import associate
    from shapely.ops import unary_union

    approved = data / "norway_focused_cnn/full_audited_water_reference/historical_vertices.json"
    assert approved.is_file() and not approved.is_symlink()
    reference, domains, query = fetch(project, data)
    lock = base.read(output / "lock.json")
    assert len(reference) == 4 and not lock["reference_read_before_lock"]
    assert abs(unary_union(list(domains.values())).area / 1.e6 - lock["area_km2"]) < 1e-8
    original = base.read(SOURCE / "results.json")
    result = {}
    for arm, views in ranks.items():
        result[arm] = {}
        for name, ranking in views.items():
            stats = {str(r): first_possible(ranking, reference, r, associate) for r in RADII}
            result[arm][name] = dict(rank_size=len(ranking), matches_by_radius_m=stats)
            if name == "after_nms":
                for suffix, k in (("low", "matched_in_first6"), ("medium", "matched_in_first32"),
                                  ("z4", "matched_at_z4")):
                    expected = original["results"][f"{arm}__{suffix}"]["matched"]
                    assert all(stats[str(r)][k] == expected[str(r)] for r in RADII)
    old_union = original["oracle_candidate_union"]["all"]
    pre = result["union_all_arms"]["before_nms"]
    assert pre["rank_size"] == old_union["before_spatial_suppression"]["distinct_geometry"]
    for radius in RADII:
        key = str(radius)
        assert pre["matches_by_radius_m"][key]["all_matches"] == old_union["before_spatial_suppression"]["maximum_matches"][key]
    for subset in ("low", "medium", "z4"):
        x = fusion.unique_positions([alarms[f"classical_{arm}__{subset}"][:, [0, 2, 3]] for arm in names])
        assert len(x) == old_union[subset]["distinct_geometry"]
        assert all(len(associate(x, reference, radius)[0]) == old_union[subset]["maximum_matches"][str(radius)]
                   for radius in RADII)
    base.save(output / "results.json", dict(rankings=result, reference_count=len(reference),
              original_fixed_prefix_association_verified=True, reference_query_summary=query,
              all_rankings_200m_verified_by_independent_linear_prefix=True, complete_reference_truth=False,
              formal_engineering_scored=False, lock_sha256=sha256((output / "lock.json").read_bytes()).hexdigest()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE / n).exists() for n in FILES):
        raise FileExistsError("Existing Norway rank and suppression results.")
    base = fusion.read_base()
    base.primary.modules(args.project, args.data)
    sys.path.insert(0, str(args.project / "denmark_rd_blind_search"))
    with TemporaryDirectory(prefix="norway_ranks_", dir=HERE) as scratch:
        output = Path(scratch)
        with patch.multiple(fusion, HERE=HERE, evaluate_reference=assess):
            fusion.run(args.project, args.data, output, base)
        if args.verify:
            hashes = {}
            for name in FILES:
                payload = (output / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Replayed ranking differs in {name}")
                hashes[name] = sha256(payload).hexdigest()
            base.save(HERE / "verification.json", dict(byte_exact=hashes, formal_engineering_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)


if __name__ == "__main__":
    main()
