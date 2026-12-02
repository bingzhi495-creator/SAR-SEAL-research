"""Quantify directional background heterogeneity in fixed maritime RD annuli."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "rd_local_scale_rank"))
import scale_rank as local
sys.path.insert(0, str(PUBLIC / "matched_excursion_connectivity"))
from probe_connectivity import development_members, rate, training_members

core = local.SCORE
MIN_PER_SECTOR = 12
RADII = (local.NEAR, local.FAR)
LIMIT = .15
COVER_GAP = .15
N_SHUFFLE = 12
SUPPORTED_POL = ("VH", "VV")


def sector_id(offsets):
    angles = np.arctan2(offsets[:, 0], offsets[:, 1])
    return np.floor((angles + np.pi / 4) / (np.pi / 2)).astype(int) % 4


def measure_ring(power, sector, centre, rng):
    if min(np.bincount(sector, minlength=4)) < MIN_PER_SECTOR:
        raise ValueError("Every sector needs the same minimum support.")
    power = np.asarray(power)
    middle, upper = np.quantile(power, [.5, .9], axis=1)
    spread = np.maximum(upper - middle, .25)
    centre = np.asarray(centre)
    pooled = (centre - upper) / spread

    def weakest(x):
        high = np.stack([np.quantile(x[:, sector == k], .9, axis=1)
                         for k in range(4)]).max(axis=0)
        return (centre - high) / spread

    actual = weakest(power)
    shuffled = np.mean([weakest(power[:, rng.permutation(len(sector))])
                        for _ in range(N_SHUFFLE)], axis=0)
    return pooled, actual, shuffled


def pairs(scores, support, labels, limit):
    pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
    gap = abs(scores[pos, None] - scores[None, neg])
    support_gap = abs(support[pos, None] - support[None, neg])
    valid = (gap <= limit) & np.all(support_gap <= COVER_GAP, axis=2)
    cost = (len(pos) + len(neg) + 1) * (1 + limit)
    left, right = linear_sum_assignment(np.where(valid, gap, 2 * cost))
    take = valid[left, right]
    hits = np.column_stack((pos[left[take]], neg[right[take]]))
    maximum = maximum_bipartite_matching(csr_matrix(valid), perm_type="column")
    assert np.count_nonzero(maximum >= 0) == len(hits)
    assert len(np.unique(hits)) == 2 * len(hits)
    return hits


def announce_coverage(calls, support, sector_support, marks, cutoff):
    atlas = {}
    represented = np.all(support >= 24, axis=1)
    full = np.all(sector_support >= MIN_PER_SECTOR, axis=(1, 2))
    assert np.all(full <= represented)
    for label, sel in (("all", np.ones(len(calls), dtype=bool)),
                       ("at_old_cutoff", calls[:,0] >= cutoff)):
        k = marks[sel]
        atlas[label] = dict(candidates=len(k), complete_sector_candidate=int((sel & full).sum()),
                            both_annuli_24_candidate=int((sel & represented).sum()),
                            original_marks=dict(Counter(k)), complete_sector_marks=dict(Counter(marks[sel & full])),
                            both_annuli_24_marks=dict(Counter(marks[sel & represented])))
    return atlas


def acquire(data, day, scope, cutoff):
    if scope == "training":
        calls = local.original(day, data, "train")
        selected, label = training_members(data, day, calls)
        marks = np.full(len(calls), "unscored_training")
    elif scope == "calibration":
        calls = local.original(day, data, "full")
        _, entries, aff, inv = core.adapt.read_truth(day, data)
        admitted = core.retained(entries, data / "dense_polar_channels" / day)
        refs = [(kind, p) for kind, p, r, c in admitted
                if core.split(day, r, c) == "cal" and core.adapt.inside(r, c)]
        mark = core.mark(calls, refs, aff, inv)
        np.testing.assert_array_equal([s for s, _ in mark], calls[:, 0])
        marks = np.array([role for _, role in mark])
        selected, label = np.empty(0, int), np.empty(0, bool)
    else:
        calls = local.original(day, data, "full" if scope == "full_supported" else "sub")
        selected, label = development_members(data, day, calls, scope, cutoff)
        views, aff, inv = core.reference_sets(day, data)
        mark = core.mark(calls, views[scope][0], aff, inv)
        np.testing.assert_array_equal([s for s, _ in mark], calls[:, 0])
        marks = np.array([role for _, role in mark])

    elements = calls[:, 1:].astype(int)
    tiles = defaultdict(list)
    for i, (r, c) in enumerate(elements):
        tiles[local.prior.audit.adapt.tile_name(r, c)].append(i)
    n_support = np.zeros((len(calls), 2), dtype=int)
    n_sector = np.zeros((len(calls), 2, 4), dtype=int)
    sectors = tuple(sector_id(ring) for ring in RADII)
    sample = {k: i for i, k in enumerate(selected)}
    result = np.full((len(selected), 3, 4), np.nan)
    for key, indices in tiles.items():
        lookup = np.asarray(indices, dtype=int)
        with np.load(data / "dense_polar_channels" / day / key, allow_pickle=False) as v:
            pos = elements[lookup] - v["offset"]
            usable = v["domain"]
            array = np.stack((v["vh"], v["vv"])).astype("f8")
        assert usable[pos[:, 0], pos[:, 1]].all()
        parts = []
        for j, ring in enumerate(RADII):
            observed, power = local.read_window(usable, array, pos, ring)
            n_support[lookup, j] = observed.sum(axis=1)
            counts = np.stack([observed[:, sectors[j] == s].sum(axis=1) for s in range(4)], axis=1)
            n_sector[lookup, j] = counts
            assert np.array_equal(counts.sum(axis=1), observed.sum(axis=1))
            parts.append((observed, power))
        for i, k in enumerate(lookup):
            if k not in sample or not np.all(n_sector[k] >= MIN_PER_SECTOR):
                continue
            r, c = pos[i]
            a = array[:, r, c]
            rng = np.random.default_rng([20261204, int(day), *elements[k].tolist()])
            for j, (observed, power) in enumerate(parts):
                mask = observed[i]
                result[sample[k], :, j * 2:j * 2 + 2] = measure_ring(
                    power[:, i, mask], sectors[j][mask], a, rng)

    vals = np.all(np.isfinite(result), axis=(1, 2))
    assert np.array_equal(vals, np.all(n_sector[selected] >= MIN_PER_SECTOR, axis=(1, 2)))
    select = selected[vals]
    score = calls[select, 0]
    support = n_support[select] / np.array([len(x) for x in RADII])
    features = result[vals]
    base = np.column_stack((score, support, features[:, 0]))
    roi = dict(pooled=base, real=np.column_stack((base, features[:, 1])),
               shuffled=np.column_stack((base, features[:, 2])))
    summary = announce_coverage(calls, n_support, n_sector, marks, cutoff)
    if scope != "training":
        chosen_refs = refs if scope == "calibration" else views[scope][0]
        gates = dict(ordinary=np.ones(len(calls), dtype=bool),
                     both_annuli_24=np.all(n_support >= 24, axis=1),
                     complete_sectors=np.all(n_sector >= MIN_PER_SECTOR, axis=(1, 2)))
        rematched = {}
        for name, gate in gates.items():
            active = gate & (calls[:, 0] >= cutoff)
            roles = Counter(role for _, role in core.mark(calls[active], chosen_refs, aff, inv))
            rematched[name] = dict(matched_ship=roles["tp"],
                extra=sum(roles[r] for r in ("explicit_nonship", "unmatched", "duplicate")),
                breakdown=dict(roles))
        summary["at_old_cutoff_rematched_after_gate"] = rematched
    summary.update(known_identified=int(len(label)), known_sector_supported=int(vals.sum()))
    return score, support, label[vals], roi, features, summary


def train(early):
    observations = defaultdict(list)
    count = {}
    for day, (score, support, label, v, _, _) in early.items():
        p, n = pairs(score, support, label, LIMIT).T
        count[day] = len(p)
        for k, x in v.items():
            observations[k].append(x[p] - x[n])
    fitted = {}
    for k, d in observations.items():
        values = np.concatenate(d)
        assert len(values) > 0
        scale = np.maximum(np.sqrt(np.mean(values ** 2, axis=0)), 1.e-3)
        x = values / scale
        model = LogisticRegression(C=.25, fit_intercept=False, max_iter=1000, tol=1.e-10)
        model.fit(np.concatenate((x, -x)), np.repeat([True, False], len(x)))
        fitted[k] = model.coef_[0]/scale
    return fitted, count


def test(data, fitted, limit):
    score, support, label, v, raw, _ = data
    p, n = pairs(score, support, label, limit).T
    return dict(pairs=len(p), admitted_roles=dict(ship=int(label.sum()), nonship=int((~label).sum())),
                median_absolute_original_score_gap=float(np.median(abs(score[p]-score[n]))) if len(p) else None,
                original_score=rate(score[p]-score[n]),
                fixed_early_heads={k: rate((x[p]-x[n])@fitted[k]) for k,x in v.items()},
                realistic_vs_shuffled_sector_penalty_by_role={
                    role: dict(cases=int(sel.sum()), med_shuffled_contrast_minus_real=np.median(
                        (raw[sel, 2]-raw[sel, 1]), axis=0).tolist() if sel.any() else None)
                    for role, sel in (("ship", label), ("nonship", ~label))},
                raw_sector_scores_ship_minus_nonship={
                    key: [rate(raw[p, a, k]-raw[n, a, k]) for k in range(4)]
                    for a, key in enumerate(("pooled","real","shuffled"))})


def run(data):
    lock = PUBLIC / "dense_polar_channels" / "thresholds.json"
    thresholds = lock.read_bytes()
    cutoff = json.loads(thresholds)["locks"]["aligned"]["cal_recall80"]
    core.scan.geolibs()
    train_data = {day: acquire(data, day, "training", cutoff) for day in local.prior.EARLY}
    fitted, train_counts = train(train_data)
    held = {}
    for day in local.prior.LATER:
        held[day] = {}
        for scope in ("full_supported", "external_supported"):
            v = acquire(data, day, scope, cutoff)
            held[day][scope] = dict(evaluation=test(v, fitted, LIMIT),
                                    tighter_gap=test(v, fitted, .10), coverage=v[-1])
            print(day, scope, len(v[0]), held[day][scope]["evaluation"]["pairs"],
                  {a:z["wins"] for a,z in held[day][scope]["evaluation"]["fixed_early_heads"].items()},
                  flush=True)
    calibration = {day: acquire(data, day, "calibration", cutoff)[-1] for day in local.prior.EARLY}
    assert lock.read_bytes() == thresholds
    return dict(arms=dict(pooled_features=7, augmented_features=11, fixed_l2_C=.25),
                min_cell_support_per_sector=MIN_PER_SECTOR, primary_pair_logit_gap=LIMIT,
                maximum_pair_annulus_fraction_gap=COVER_GAP, permutations=N_SHUFFLE,
                channels=list(SUPPORTED_POL), ring_cells=[len(x) for x in RADII],
                calibration=calibration,
                training={d: dict(coverage=v[-1], ascertained_pair_count=train_counts[d]) for d,v in train_data.items()},
                held_out=held, reference_scope="historical development only", formal_confirmation="unscored",
                old_threshold_sha256=hashlib.sha256(thresholds).hexdigest(), old_threshold=cutoff,
                written_candidate_cache_count=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    outcome = run(args.data)
    (HERE / "results.json").write_text(json.dumps(outcome, indent=2, allow_nan=False)+"\n", encoding="utf8")

