from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "opensar_2228_targeted_intake" / "frozen_receipt.json"
CAL = HERE / "calibration.json"
RECEIPT = HERE / "receipt.json"


def check_point(row):
    tp, fp, p, n = (row[k] for k in ("tp", "fp", "ships", "explicit_nonships"))
    assert 0 <= tp <= p and 0 <= fp <= n
    assert row["precision"] == (tp / (tp + fp) if tp + fp else None)
    assert row["recall"] == (tp / p if p else None)
    assert row["explicit_fpr"] == (fp / n if n else None)


def verify():
    original = json.loads(PRIOR.read_bytes())
    locked = json.loads(CAL.read_bytes())
    new = json.loads(RECEIPT.read_bytes())
    assert sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() == locked["protocol_sha256"]
    assert sha256(CAL.read_bytes()).hexdigest() == new["calibration_sha256"]
    assert new["physical_input_matched"] and new["training_updates_on_test"] == 0
    assert new["formal_scored_water_km2"] == 0
    assert new["stopped"] == "all_eligible_vh_crops_decoded"
    for field in ("actual_compressed_bytes", "prefix_sha256", "decoded"):
        assert new[field] == original[field]
    assert sum(sum(r.values()) for r in new["decoded"].values()) == 220
    assert all(item["3"]["explicit_nonship"] == 0
               for item in locked["validation_mother_swath_counts"].values())
    for arm in locked["models"].values():
        assert not arm["offsets"]["3"]["calibrated"] and arm["offsets"]["3"]["offset"] == 0
        for variant in arm["comparisons"].values():
            assert variant["cuts"]["joint90_80"] is None
            for by_percent in variant["by_scene"].values():
                for percent in ("1", "3", "5"):
                    row = by_percent[percent]
                    check_point(row)
                    assert row["fp"] <= int(percent) * row["explicit_nonships"] // 100
    for scene, centers in new["scenes"].items():
        for center, stats in centers.items():
            pos, neg = stats["ships"], stats["explicit_nonships"]
            prior = original["local_scores"][scene]["all"][center]["brightness"]["score"]
            assert (pos, neg) == (prior["ships"], prior["explicit_nonships"])
            counts = stats["selected_swath_populations"]
            assert sum(r["ship"] for r in counts.values()) == pos
            assert sum(r["explicit_nonship"] for r in counts.values()) == neg
            limits = stats["oracle_by_swath"]
            cap = limits["free_choice_of_model_and_threshold"]
            for arm, variants in stats["threshold_comparisons"].items():
                for protocol in variants.values():
                    for row in protocol["locked"].values():
                        if row is not None:
                            check_point(row)
                            assert (row["ships"], row["explicit_nonships"]) == (pos, neg)
                    groups = protocol["by_selected_swath_5pct"]
                    for label, row in groups.items():
                        check_point(row)
                        assert (row["ships"], row["explicit_nonships"]) == (
                            counts[label]["ship"], counts[label]["explicit_nonship"])
                    for field in ("tp", "fp", "ships", "explicit_nonships"):
                        assert sum(r[field] for r in groups.values()) == protocol["locked"]["5"][field]
                selected = limits[arm]
                indiv = selected["single_scene_threshold"]
                assert cap["min_fp_at_80_recall"] <= selected["min_fp_at_80_recall"] <= indiv["min_fp_at_80_recall"]
                for budget, highest in cap["budget_highest_tp"].items():
                    assert 0 <= indiv["budget_highest_tp"][budget] <= selected["budget_highest_tp"][budget] <= highest <= pos
            print(scene, center, "objects", pos, neg, "max 90/80", cap["can_reach_precision90_recall80"],
                  "min FP at 80 recall", cap["min_fp_at_80_recall"],
                  "best precision at 80 recall", round(cap["best_80_recall_precision"], 4))
    print("Verified thresholds, source fingerprint, disjoint totals and bounds relationships.")


if __name__ == "__main__":
    verify()
