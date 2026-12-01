"""Describe the attainable test-date ranking retrospectively, separately from locked-threshold scores."""
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from equal_budget_flights.score import curve, geometry, mark


def counts(point):
    return {k:point[k] for k in ("tp","fp","precision","recall","fp_per_1000_km2")} if point else None


def summarize(marks, ships, area):
    sequence = curve(marks, ships, area)
    best = max((p for p in sequence if p["precision"] is not None and p["precision"] >= .9 and p["fp_per_1000_km2"] <= 1),
               default=None, key=lambda p:(p["recall"], p["threshold"]))
    first = next((p for p in sequence if p["recall"] >= .8), None)
    # A deliberately optimistic count with all unmatched and duplicate alerts omitted.
    max_tp = 0
    for p in sequence:
        counter = p["breakdown"]
        if 1000 * counter.get("explicit_nonship", 0) / area <= 1:
            max_tp = max(max_tp, counter.get("tp", 0))
    precision_envelope = 0.
    prev_recall = 0.
    areas = []
    for p in sequence:
        if p["precision"] is not None:
            areas.append([p["recall"] - prev_recall, p["precision"]])
            prev_recall = p["recall"]
    ap = 0.
    for delta, precision in reversed(areas):
        precision_envelope = max(precision_envelope, precision)
        ap += delta * precision_envelope
    return dict(reference_ships=ships, area_km2=area, interpolated_ap=float(ap),
                retrospective_maximum_with_both_budgets=counts(best),
                retrospective_first_80pct=counts(first),
                max_tp_if_only_explicit_nonship_associations_count_against_area_budget=max_tp)


if __name__ == "__main__":
    result = {}
    for date in ("20200706", "20200719"):
        result[date] = {}
        for coast in ("ne", "gshhg"):
            geom = geometry(date, coast)
            result[date][coast] = {}
            for mode in ("slc", "paired24", "paired328"):
                rows, ships, area = mark(date, OUT/"private"/mode/(date+".json"), geom)
                result[date][coast][mode] = summarize(rows, ships, area)
    (OUT/"frontier.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
