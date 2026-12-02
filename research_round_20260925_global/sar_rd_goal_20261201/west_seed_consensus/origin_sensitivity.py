"""Probe whether minor reconstructed-origin changes alter July-only selection."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import numpy as np

from early_reference import references
from score import EARLY, EARLY_AREA, METHODS, early_scales, read_scores, save, sorted_marks, summarize

OFFSETS_M = {"20200719": .5, "20200724": .005}
MODES = ("cal_strict", "cal_recall80")


def summarize_values(values):
    finite = [v for v in values if v is not None]
    return dict(min=min(finite, default=None), max=max(finite, default=None),
                distinct_finite=len(set(finite)), no_cutoff=sum(v is None for v in values))


def run(data, project, scratch):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene
    scales = early_scales(data)
    choices = {}
    for day in EARLY:
        _, center = references(project, data, day)
        scores = read_scores(data, scratch, day, "full", scales)
        step = OFFSETS_M[day]
        positions = ((0., 0.), (step, 0.), (-step, 0.), (0., step), (0., -step))
        measurements = []
        for dx, dy in positions:
            grid = replace(center, origin=center.origin + np.array([dx, dy]))
            events, transform = references(project, data, day, grid=grid)
            counts = dict(Counter(role for role, _ in events))
            marks = {name: sorted_marks(mark_scene, arr, events, transform) for name, arr in scores.items()}
            measurements.append(dict(roles=counts, marks=marks))
        choices[day] = measurements
    day_a, day_b = EARLY
    results = {key: {mode: [] for mode in MODES} for key in METHODS}
    denominators = set()
    for first, second in product(choices[day_a], choices[day_b]):
        n = first["roles"]["ship"] + second["roles"]["ship"]
        denominators.add(n)
        for key in METHODS:
            rows = {day_a: first["marks"][key], day_b: second["marks"][key]}
            cuts = summarize(rows, n, EARLY_AREA, conservative=True)
            for mode in MODES:
                results[key][mode].append(cuts[mode])
    return dict(role_counts_by_variant={day: [x["roles"] for x in choices[day]] for day in EARLY},
                coordinate_challenges_m=OFFSETS_M, combinations=25, ships_possible=sorted(denominators),
                ignored_count_as_extra=True,
                cutoffs={key: {mode: summarize_values(v) for mode, v in record.items()}
                         for key, record in results.items()},
                interpretation="local one-axis perturbations, hypothetical sources of eligibility sensitivity")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, run(a.data, a.project, a.scratch))

