"""Measure selected known May objects under leave-one-acquisition-out fitting."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from model import ARMS, EARLY, MAY, SEEDS, cohort, fit_head, normalize
from study import save


def known_stats(estimate, labels):
    expected = (4 * int(np.sum(labels == 2)) + 4) // 5
    threshold = np.sort(estimate[labels == 2])[-expected]
    positive = int(np.sum((labels == 2) & (estimate >= threshold)))
    negative = int(np.sum((labels == 1) & (estimate >= threshold)))
    return dict(ships_at_80percent_known=positive, explicit_nonships_at_that_cut=negative,
                auc_on_selected_objects=float(roc_auc_score(labels == 2, estimate)))


def holdout(data, project):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    samples, _, center, scale = cohort(data, project, True)
    out = {}
    for day in MAY:
        right, labels = samples[day]
        by_input = {"original": known_stats(right[:, 0], labels)}
        others = {k: v for k, v in samples.items() if k != day}
        assert day not in others
        for name, (may, scene, raw) in ARMS.items():
            source = others if may else {k: others[k] for k in EARLY}
            nets = [fit_head(source, center, scale, seed, scene_risk=scene, score_only=raw)[0] for seed in SEEDS]
            with torch.no_grad():
                design = normalize(right, center, scale, raw)
                change = torch.stack([net(design).flatten() for net in nets]).mean(0).numpy()
            by_input[name] = known_stats(right[:, 0] + change, labels)
        out[day] = dict(quantified_only_registered_known_candidates=True,
                        total_known_ships=int(np.sum(labels == 2)),
                        total_known_nonships=int(np.sum(labels == 1)),
                        measures=by_input)
    return dict(known_reference_candidates_only=True, fit_excludes_held_acquisition_labels=True,
                did_not_select_frozen_threshold=True, dates=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, holdout(args.data, args.project))
