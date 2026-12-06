"""Strict common-ground-cell AIS comparisons for the already locked aperture scores."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


JOINT_LOOKS = {"disjoint": (1, 2), "all_three": (0, 1, 2)}


def count_matches(distances, radius):
    """Return the cardinality of the largest one-to-one set of eligible pairs."""
    eligible = distances <= radius
    refs, candidates = linear_sum_assignment(~eligible)
    return int(eligible[refs, candidates].sum())


def compare_strict_apertures(positions, ranks, radii):
    """Score each joint grid peak at every contributing look for the same vessel."""
    report = {}
    for branch, indices in JOINT_LOOKS.items():
        views = [positions[index] for index in indices]
        identities = sorted(set.intersection(*(set(view) for view in views)))
        locations = [np.asarray([view[key] for key in identities], dtype=float).reshape((-1, 2))
                     for view in views]
        matches = {}
        for arm, candidates in ranks[branch].items():
            # The radar minimum-z combines each look at the same candidate cell.
            # A vessel may be paired to it only if that cell is close at every look.
            distances = np.maximum.reduce([cdist(xy, candidates[:, 1:]) for xy in locations])
            matches[arm] = {str(r): dict(top20=count_matches(distances[:, :20], r),
                                        z4=count_matches(distances[:, candidates[:, 0] >= 4], r))
                            for r in radii}
        report[branch] = dict(shared_identity_count=len(identities), matches=matches)
    return report
