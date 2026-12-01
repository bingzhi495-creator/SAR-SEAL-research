"""Apply the unchanged pre-July historical rule to ordinary development predictions only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from shapely.geometry import shape
from shapely.prepared import prep

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
LOCAL = OUT / "private"
LOCAL.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
from historical_revisit.evaluate import History, eligible, replay, read
from score_ground import geocode, metrics, reference_by_product

DAYS = ("20200724", "20200824", "20200910")
HEAT = ("unadapted", "aligned", "mismatched", "rd_supervised")
OLD = ("focused_vh", "vh", "vv", "dual", "paired")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def predicted(day, model):
    if model in ("aligned", "mismatched"):
        return ROOT / "unsupervised_heatmap_bridge/private" / day / (model + ".json")
    if model in ("unadapted", "rd_supervised"):
        stem = {"unadapted": "focused_to_rd", "rd_supervised": "rd_to_rd"}[model]
        return ROOT / "heatmap_transfer/private" / day / (stem + ".json")
    if model == "focused_vh":
        return ROOT / "later_acquisitions" / day / "private/base_zero100.json"
    return ROOT / "later_polar_transfer/private" / day / (model + ".json")


def one_cut(before, after, removed, cut, n, area):
    if cut is None:
        return None
    base = [r for r in before if r[0] >= cut]
    kept = [r for r in after if r[0] >= cut]
    first = {r[2] for r in base if r[1] == "tp"}
    second = {r[2] for r in kept if r[1] == "tp"}
    return dict(threshold=cut,
                before=metrics(Counter(r[1] for r in base), n, area, cut),
                after=metrics(Counter(r[1] for r in kept), n, area, cut),
                original_ships_lost=len(first - second),
                new_ships_gained=len(second - first),
                directly_removed_previously_retained=dict(
                    Counter(r[1] for r in base if removed[r[3]])))


def main(day):
    source = ROOT / "later_acquisitions" / day / "private"
    sea, = read(source / "water_ne.geojson")["features"]
    scene = sea["properties"]["product"]
    area = sea["properties"]["area_km2"]
    regions = {scene: prep(shape(sea["geometry"]))}
    pieces = {
        str(p["properties"]["id"]): prep(shape(p["geometry"]))
        for p in read(source / "searchable.geojson")["features"]
    }
    truth = reference_by_product(source / "source.csv", regions)[scene]
    counts = Counter(role for role, _ in truth)
    hist = History()
    assert hist.audit == read(ROOT / "historical_revisit/history_counts.json")
    refs = hist.lookup([p for _, p in truth])
    covered = Counter(truth[k][0] for k in np.flatnonzero(eligible(refs, 2)))
    prior = read(ROOT / "historical_revisit" / (day + ".json"))["ne"]
    assert covered["ship"] == prior["history_at_reference"]["two_dates"]["ship"][
        "in_suppression_zone"]
    official = read(ROOT / "unsupervised_heatmap_bridge" / ("score_" + day + ".json"))["models"]
    unlabelled = read(ROOT / "unlabelled_cutoff/result.json")["dates"][day]["models"]
    counts_cuts = read(ROOT / "unlabelled_cutoff/thresholds.json")["rd_counts_and_thresholds"]
    rd_cuts = read(ROOT / "unsupervised_heatmap_bridge/rd_thresholds.json")
    results = dict(date=day,
                   area_km2=area,
                   references=dict(counts),
                   historical_screen_area_km2=prior["footprint_km2"]["two_dates"],
                   references_in_screen=dict(covered),
                   models={})
    for m in HEAT + OLD:
        path = predicted(day, m)
        args = SimpleNamespace(validation=source / "native",
                               safe=ROOT / "engineering_local/safe_annotations",
                               predictions=path,
                               format="projected")
        calls = geocode(args, regions, pieces, len(pieces)).get(scene, [])
        withheld = eligible(hist.lookup([p for _, p, _ in calls]), 2)
        before = replay(truth, calls, np.arange(len(calls)))
        after = replay(truth, calls, np.flatnonzero(~withheld))
        out = dict(chart_candidates_on_water=len(calls),
                   candidates_removed_before_merging=int(withheld.sum()))
        if m in HEAT:
            policies = {
                "rd_calibrated": rd_cuts[m],
                "unlabelled_counts": {
                    k: v["threshold"]
                    for k, v in counts_cuts[m].items()
                } if m in counts_cuts else {}
            }
            for policy, cuts in policies.items():
                out[policy] = {}
                for tier, cut in cuts.items():
                    item = one_cut(before, after, withheld, cut, counts["ship"], area)
                    expected = official[m]["rd_thresholds"][
                        tier] if policy == "rd_calibrated" else unlabelled[m][tier]
                    if item is None:
                        assert expected is None
                    else:
                        assert all(item["before"][k] == expected[k] for k in item["before"])
                    out[policy][tier] = item
            if m not in counts_cuts:
                out["unlabelled_counts"] = None
        results["models"][m] = out
        # No coordinates or images. Sparse ship/candidate indices support paired identity checks at retrospective thresholds.
        marks = dict(before=[[s, r, ship, int(i), bool(withheld[i])] for s, r, ship, i in before],
                     after=[[s, r, ship, int(i), False] for s, r, ship, i in after])
        (LOCAL / f"{day}_{m}.json").write_text(json.dumps(marks, separators=(",", ":")),
                                               encoding="utf8")
    save(OUT / (day + ".json"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day", choices=DAYS)
    main(parser.parse_args().day)
