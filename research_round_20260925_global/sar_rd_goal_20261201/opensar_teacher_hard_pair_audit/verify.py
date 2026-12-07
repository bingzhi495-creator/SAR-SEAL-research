"""Confirm paired counts, permutation summaries and the decision under the fixed admission gate."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWS = ("rd", "focused", "focused_brightness")


def check(receipt):
    scope = receipt["cohort"]
    comparisons = receipt["checks"]
    for record_name, key in (("train_fold_out", "train"), ("validation", "val"),
                             ("validation_location_held_out", "val_strict")):
        mother_count = comparisons[record_name]
        population = scope[key]
        assert len(mother_count) == population["parents"]
        assert sum(r["ships"] for r in mother_count.values()) == population["ships"]
        assert sum(r["explicit_nonships"] for r in mother_count.values()) == population["explicit_nonships"]
        for scene in mother_count.values():
            strict, relaxed = scene["hard_near"], scene["hard_without_margin"]
            assert strict["pairs"] <= relaxed["pairs"]
            for result in (strict, relaxed):
                pairs = result["pairs"]
                assert pairs <= min(scene["ships"], scene["explicit_nonships"])
                categories = result["wins"]
                assert all(sum(categories[k].values()) == pairs for k in VIEWS)
                delta = result["corrections"]
                assert delta["net"] == delta["gained"] - delta["lost"]
                assert delta["net"] == categories["focused"]["wins"] - categories["rd"]["wins"]
                if pairs and result is strict:
                    assert result["rd_absolute_margin_min_median_max_iqr"][2] <= .75
                null = result["same_group_role_permutation"]
                assert null["repetitions"] == 127 and null["movable_pairs"] <= pairs
                if pairs:
                    lower, median, upper = null["wins_min_median_max"]
                    assert 0 <= lower <= median <= upper <= pairs
                    assert 0 <= null["null_at_least_real"] <= 127
    strict = comparisons["validation_location_held_out"]
    admissible = len(strict) == 2 and all(
        score["hard_near"]["pairs"] >= 8 and score["hard_near"]["corrections"]["net"] > 0
        and score["hard_near"]["wins"]["focused"]["wins"] >
        score["hard_near"]["same_group_role_permutation"]["wins_min_median_max"][1]
        for score in strict.values())
    assert receipt["selective_distillation_admission"] is admissible
    assert receipt["student_distillation_updates"] == receipt["formal_scored_water_km2"] == 0
    assert receipt["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()


if __name__ == "__main__":
    raw = (HERE / "receipt.json").read_bytes()
    check(json.loads(raw))
    print("Verified paired rankings, controls, cohorts and admission", sha256(raw).hexdigest())
