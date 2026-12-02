"""Evaluate fixed same-score candidate pairs after a blind sorted score replay."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from model import HERE, SCORE, prior


def anchor_rows(calls, refs, aff, inv):
    points = np.stack([x for _, x, _ in prior.xyz(calls, inv, aff)])
    tree = cKDTree(np.stack([pos for _, pos in refs]))
    neighbors = tree.query_ball_point(points, 200.)
    object_to_first_row = {}
    for i, values in enumerate(neighbors):
        if len(values) == 1 and refs[values[0]][0] in ("ship", "nonship"):
            object_to_first_row.setdefault(values[0], i)
    role = np.array([refs[j][0] for j in object_to_first_row])
    return np.array(list(object_to_first_row.values()), dtype=int), role


def pair_set(scores, roles):
    positive = np.flatnonzero(roles == "ship")
    negative = np.flatnonzero(roles == "nonship")
    differences = np.abs(scores[negative, None] - scores[None, positive])
    nearest = positive[np.argsort(differences, kind="stable", axis=1)[:, :3]]
    left = np.repeat(negative, nearest.shape[1])
    right = nearest.flatten()
    return left, right


def to_score(base, chosen):
    order = np.lexsort((chosen[:, 2], chosen[:, 1]))
    source = np.lexsort((base[:, 2], base[:, 1]))
    np.testing.assert_array_equal(base[source, 1:], chosen[order, 1:])
    return chosen[order[np.argsort(source)], 0]


def comparison(margin, base):
    return dict(pairs=len(margin), boat_wins=int((margin > 0.).sum()),
                ties=int((margin == 0.).sum()), flips_in_favor=int(((base < 0) & (margin > 0)).sum()),
                flips_against=int(((base > 0) & (margin < 0)).sum()))


def run(data):
    prior.HERE = HERE
    SCORE.scan.geolibs()
    lock = hashlib.sha256((HERE / "thresholds.json").read_bytes()).hexdigest()
    report = {}
    for day in prior.LATER:
        scopes, aff, inv = SCORE.reference_sets(day, data)
        report[day] = {}
        assert lock == prior.get(HERE / f"scores_{day}.json")["july_locks_sha256"]
        for scope, suffix in (("full_supported", ""), ("external_supported", "_sub")):
            refs, _ = scopes[scope]
            with np.load(data / HERE.name / f"{day}{suffix}_calls.npz") as source:
                ordinary = source["ordinary"]
                rows, roles = anchor_rows(ordinary, refs, aff, inv)
                anchor_score = ordinary[rows, 0]
                left, right = pair_set(anchor_score, roles)
                base = anchor_score[right] - anchor_score[left]
                near = np.abs(base) <= .25
                output = {}
                for name in source.files:
                    value = to_score(ordinary, source[name])[rows]
                    margin = value[right] - value[left]
                    output[name] = dict(all_pairs=comparison(margin, base),
                        within_quarter_original_logit=comparison(margin[near], base[near]))
            report[day][scope] = dict(exclusive_anchor_roles=Counter(roles.tolist()), scores=output)
    prior.put("conditional.json", dict(same_day_known_original_score_nearest_pairs=report,
        july_thresholds_sha256=lock))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    run(cli.parse_args().data)
