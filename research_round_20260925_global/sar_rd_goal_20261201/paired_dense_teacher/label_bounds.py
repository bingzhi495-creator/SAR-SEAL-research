"""Bound fixed-threshold alarm precision under a deliberately favorable reading of unknowns."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bound(point, area):
    if point is None:
        return None
    counts = point["breakdown"]
    n = sum(counts.values())
    explicit = counts.get("explicit_nonship", 0)
    assert n == point["tp"] + point["fp"] + counts.get("ignored", 0)
    budget = math.floor(area / 1000)
    return {"all_retained_alarms_including_ignored": n, "explicit_nonship": explicit,
            "upper_precision_if_all_other_alarms_are_correct": (n-explicit)/n if n else None,
            "lower_false_alarms_per_1000km2_if_all_explicit_labels_hold": 1000*explicit/area,
            "minimum_explicit_reports_reclassified_to_allow_p90": max(0, explicit - n//10),
            "minimum_explicit_reports_reclassified_to_allow_area_budget": max(0, explicit-budget)}


def main():
    cases = {"pooled": json.loads((HERE/"pooled.json").read_text(encoding="utf-8"))}
    for day in ("20200824","20200910"):
        cases[day] = json.loads((HERE/f"scores_{day}.json").read_text(encoding="utf-8"))
    summary = {}
    for day,scopes in cases.items():
        summary[day] = {}
        for scope,row in scopes.items():
            summary[day][scope] = {
                arm:{key:bound(point, row["area_km2"]) for key,point in metrics["locked"].items()}
                for arm,metrics in row["models"].items()}
    (HERE/"label_bounds.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
