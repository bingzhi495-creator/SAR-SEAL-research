"""Audit the wider physical training bound when threshold ties favor feasibility."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from fit_budget import EARLY, HERE, WIDE_CAP, labelled, load_models, open_bank, optimize, save, transform
from verify_training import primary_bounds


def run(data, project):
    mean, spread, _ = load_models(data)
    observed, shuffled, roles = [], [], []
    for day in EARLY:
        bank = open_bank(data, project, day, "train")
        rows, y, _ = labelled(data, project, day, bank.calls)
        keep = bank.valid[rows] & (y > 0)
        observed.append(bank.variables[rows[keep]])
        shuffled.append(bank.shuffled[rows[keep]])
        roles.append(y[keep])
    x, control = np.vstack(observed), np.vstack(shuffled)
    ship = np.concatenate(roles) == 2
    phi = transform(x, control, mean, spread, "physical")
    _, receipt = optimize(phi, x[:, 0], ship, "known_budget3", cap=WIDE_CAP, margin=0.)
    support = primary_bounds("physical_known_budget3", receipt, int(ship.sum()), int((~ship).sum()), WIDE_CAP)
    save(HERE / "zero_margin.json", dict(fit=receipt, integer_count=support, clear_threshold_margin=0.,
                                        known_ship=int(ship.sum()), known_nonship=int((~ship).sum()),
                                        favorable_nonship_tie_allowed=True, posthoc_training_diagnostic=True,
                                        scored_in_development=False, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    a = parser.parse_args()
    run(a.data, a.project)
