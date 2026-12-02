"""Compute a necessary change to the original logit ranking under an area budget."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_envelope_ceiling"))
from audit_ceiling import associations, evaluator, LATER, max_assign, SCOPE
sys.path.insert(0, str(HERE.parent / "rd_local_scale_rank"))
from scale_rank import original

WIDTHS = (0., .1, .25, .5, .75, 1., 1.5, 2., 3., 4.)


def count_matches(days, minimum_score, inclusive=False):
    by_day = {}
    for day, scene in days.items():
        eligible = (scene["scores"] >= minimum_score if inclusive
                    else scene["scores"] > minimum_score)
        hit, _, _ = max_assign(np.flatnonzero(eligible & scene["linked"]),
                               scene["links"], scene["sites"])
        by_day[day] = hit
    return dict(total=sum(by_day.values()), by_day=by_day)


def prepare(days):
    return {day: dict(scene, linked=np.array([bool(k) for k in scene["links"]]))
            for day, scene in days.items()}


def upper_at(days, negative_floor, width):
    return count_matches(prepare(days), negative_floor - width)


def width_boundary(days, negative_floor, needed):
    days = prepare(days)
    scores = np.unique(np.concatenate([v["scores"][v["linked"]] for v in days.values()]))
    if not len(scores) or count_matches(days, scores[0], inclusive=True)["total"] < needed:
        return dict(strict_width_boundary=None, full_pool_upper=count_matches(days, -np.inf))
    lo, hi = 0, len(scores)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count_matches(days, scores[mid], inclusive=True)["total"] >= needed:
            lo = mid
        else:
            hi = mid
    critical = float(scores[lo])
    above = count_matches(days, critical)
    at = count_matches(days, critical, inclusive=True)
    assert above["total"] < needed <= at["total"]
    return dict(strict_width_boundary=negative_floor - critical, critical_original_score=critical,
                strict_original_score_prefix=above, inclusive_original_score_prefix=at,
                full_pool_upper=count_matches(days, -np.inf))


def inspect(data):
    evaluator.scan.geolibs()
    groups = {scope: {} for scope in SCOPE}
    for day in LATER:
        recorded, aff, inverse = evaluator.reference_sets(day, data)
        for scope, short in SCOPE.items():
            refs, area = recorded[scope]
            calls = original(day, data, short)
            links, explicit, extra = associations(calls, refs, aff, inverse)
            groups[scope][day] = dict(scores=calls[:, 0].astype(np.float64), links=links,
                sites=len(refs), area=area, refs=Counter(role for role, _ in refs),
                confirmed=explicit, benchmark=extra)
    return groups


def run(data):
    report = {}
    for scope, days in inspect(data).items():
        area = sum(scene["area"] for scene in days.values())
        ships = sum(scene["refs"]["ship"] for scene in days.values())
        budget = int(area // 1000)
        needed = (4 * ships + 4) // 5
        row = dict(area_km2=area, ships=ships, extra_budget=budget, required_ship_matches=needed)
        for definition in ("confirmed", "benchmark"):
            negatives = np.sort(np.concatenate([v["scores"][v[definition]] for v in days.values()]))
            assert len(negatives) > budget
            floor = float(negatives[-1 - budget])
            row[definition] = dict(negative_count=len(negatives), negative_floor=floor,
                upper_at_width={str(w): upper_at(days, floor, w) for w in WIDTHS},
                **width_boundary(days, floor, needed))
        report[scope] = row
    (HERE / "width_bound.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    run(cli.parse_args().data)
