"""Count the true reference and extra groups at the small area budget explicitly."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import groupby
from pathlib import Path

import numpy as np

from tail_density import HERE, LATER, METHODS, evaluate_heads as evaluator, get, fit_and_score


def review(rows, budget, total):
    counts = Counter()
    best = best_precise = None
    for s, v in groupby(sorted(rows,key=lambda x:-x[0]),key=lambda x:x[0]):
        counts.update(role for _,role in v)
        tp = counts["tp"]
        extra = sum(counts[k] for k in ("explicit_nonship","unmatched","duplicate"))
        if extra > budget:
            break
        rec = dict(score=s,known_ship_matches=tp,extra_reports=extra,matches_fraction=tp/total,
                   counts=dict(counts))
        if best is None or tp>best["known_ship_matches"]:
            best = rec
        if tp>0 and tp>=9*extra and (best_precise is None or tp>best_precise["known_ship_matches"]):
            best_precise=rec
    return best,best_precise


def run(data):
    evaluator.scan.geolibs()
    aggregate = defaultdict(list)
    exposure = 0.
    ships = 0
    for day in LATER:
        groups,aff,inv = evaluator.reference_sets(day,data)
        events,area=groups["full_supported"]
        exposure += area
        ships += sum(k=="ship" for k,_ in events)
        with np.load(data/HERE.name/f"{day}_calls.npz",allow_pickle=False) as scores:
            for k in METHODS:
                aggregate[k].extend(evaluator.mark(scores[k],events,aff,inv))
    assert ships==165 and abs(exposure-3207.8956)<1e-8
    max_extra=int(exposure//1000)
    old=get(HERE/"pooled.json")["full_supported"]["models"]
    result={}
    for method,values in aggregate.items():
        best,precise=review(values,max_extra,ships)
        assert (0 if best is None else best["known_ship_matches"])==old[method]["ranking"]["max_tp_at_area_budget"]
        assert (0. if precise is None else precise["matches_fraction"])==old[method]["ranking"]["largest_recall_at_precision90_density1"]
        result[method]=dict(area_only=best, area_and_baseline_precision90=precise)
    fit_and_score.HERE=HERE
    fit_and_score.put("area_verify.json",dict(max_extra=max_extra,known_ships=ships,area_km2=exposure,
        results=result,thresholds_sha256=hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    run(p.parse_args().data)
