"""Independently recompute training classifications and turn dual values into count bounds."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_budget import EARLY, HERE, MARGIN, ORIGINAL_HIGH, load_models, labelled, open_bank, save, transform


def primary_bounds(name, row, n_ship, n_nonship, cap):
    high_recall = name.endswith("recall80")
    dual = row["objective_bound"]
    feasible = row["incumbent"]
    if high_recall:
        lower = row["unavoidable_negative"]
        if dual is not None:
            # objective <= false_count + 0.001*cap since the other term is nonpositive.
            lower = max(lower, int(np.ceil(dual - .001*cap - 2e-6)))
        return dict(quantity="minimum_nonship_flag_with_recall_constraint", lower=int(lower),
                    upper=None if feasible is None else feasible["flags_nonship"])
    if row["status"] == 2:
        return dict(quantity="maximum_ship_flag_with_nonship_constraint", infeasible=True)
    upper = n_ship - row["impossible_positive"]
    if dual is not None:
        upper = min(upper, int(np.floor(-dual + .001*cap + min(3, n_nonship)*1e-5 + 2e-6)))
    return dict(quantity="maximum_ship_flag_with_nonship_constraint",
                lower=None if feasible is None else feasible["flags_ship"], upper=int(upper))


def run(data, project):
    mean, spread, coefs = load_models(data)
    original, swapped, roles = [], [], []
    for day in EARLY:
        b = open_bank(data, project, day, "train")
        rows, role, _ = labelled(data, project, day, b.calls)
        use = b.valid[rows] & (role > 0)
        original.append(b.variables[rows[use]])
        swapped.append(b.shuffled[rows[use]])
        roles.append(role[use])
    values, wrong, y = np.vstack(original), np.vstack(swapped), np.concatenate(roles) == 2
    n, m = int(y.sum()), int((~y).sum())
    offers = {}
    for suffix in ("", "_wide"):
        report = json.loads((HERE / f"training{suffix}.json").read_bytes())
        assert n == report["known_ship"] and m == report["known_nonship"]
        cap = report["l1_limit"]
        for name, record in report["fits"].items():
            bounds = primary_bounds(name, record, n, m, cap)
            if record["incumbent"] is None:
                assert name not in coefs
                offers[name] = bounds
                continue
            family, w, verified_cap = coefs[name]
            assert verified_cap == cap
            phi = transform(values, wrong, mean, spread, family)
            correction = np.sum(phi * w[None], axis=1)
            score = values[:, 0] + correction
            above = score >= ORIGINAL_HIGH
            replay = dict(ship=int(np.sum(y & above)), nonship=int(np.sum(~y & above)))
            original_n = record["incumbent"]
            assert replay == dict(ship=original_n["cutoff_ship"], nonship=original_n["cutoff_nonship"])
            assert np.max(np.abs(correction)) <= cap + 2e-6
            if name.endswith("recall80"):
                assert np.sum(y & (score >= ORIGINAL_HIGH + MARGIN - 2e-6)) >= (4*n+4)//5
            else:
                assert np.sum(~y & (score > ORIGINAL_HIGH - MARGIN + 2e-6)) <= 3
            offers[name] = dict(count_bound=bounds, exact_nominal_rescore=replay,
                                rowwise_l1_bound_verified=True)
    save(HERE / "training_check.json", dict(certified_integer_count_intervals=offers,
             all_models_and_infeasible_arms_checked=True, later_reference_read=False,
             known_ships=n, known_nonships=m))
    print("Verified training forecasts and integer objective bounds.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    a = p.parse_args()
    run(a.data, a.project)
