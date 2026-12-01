"""One-to-one detection bounds using only public aggregate historical counts."""
from fractions import Fraction
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(folder, filename):
    return json.loads((ROOT / folder / filename).read_text(encoding="utf8"))


def bounds(alerts, known, hits, area):
    if not 0 <= hits <= min(known, alerts):
        raise ValueError("One-to-one counts disagree")
    misses = known - hits
    # Even assigning a distinct true vessel to every alert leaves these known misses.
    upper = Fraction(alerts, alerts + misses) if alerts + misses else None
    max_false = min(math.floor(area / 1000), alerts // 10)
    return dict(alarms=alerts, matched_known=hits, missed_known=misses,
                recall_upper_if_every_alert_correct=float(upper) if upper is not None else None,
                ruled_out_at_recall_80=upper < Fraction(4, 5) if upper is not None else None,
                minimum_additional_true_alerts_for_precision_and_area=max(0, alerts-max_false-hits) if alerts else None,
                unassociated=alerts-hits)


def run():
    blind = "denmark_rd_blind_search"
    area = load(blind, "blind_search.json")["combined_exposure_km2"]
    classic = load(blind, "results.json")
    learned = load("denmark_source_transfer", "results.json")
    known = classic["unique_evaluable_references"]
    assert known == learned["unique_evaluable_references"]
    scenarios = {}
    for family, groups in (("intensity", classic["outcomes"]), ("source_trained", learned["observations"])):
        for name, points in groups.items():
            for setting, row in points.items():
                for radius in (120, 240):
                    r = row[f"within_{radius}m"]
                    hits = r["reference_matches"] if family == "intensity" else r["matches"]
                    scenarios[f"{family}/{name}/{setting}/{radius}m"] = bounds(row["alarms"], known, hits, area)
    # Count integer assignments directly to check the upper bound and required confirmations.
    for r in scenarios.values():
        a, h, m = r["alarms"], r["matched_known"], r["missed_known"]
        optimistic = max(((h+t)/(h+t+m) for t in range(a-h+1) if h+t+m), default=None)
        assert optimistic == r["recall_upper_if_every_alert_correct"]
        valid = [t for t in range(a-h+1) if 10*(h+t) >= 9*a and 1000*(a-h-t) <= area]
        assert (min(valid) if a else None) == r["minimum_additional_true_alerts_for_precision_and_area"]
    return dict(searched_km2=area, known_evaluable=known, scenarios=scenarios)


if __name__ == "__main__":
    (HERE / "bounds.json").write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n", encoding="utf8")
