"""Audit aggregate pairwise RD study results and reproduce baseline checks."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "opensar_2228_targeted_intake" / "frozen_receipt.json"


def read(path):
    return json.loads(path.read_bytes())


def verify_calibration(data):
    assert data["train_mothers"] == 10 and len(data["calibration_mothers"]) == 2
    assert data["fit_counts"] == {"ship": 265, "explicit_nonship": 86}
    assert data["validation_counts"] == {"ship": 87, "explicit_nonship": 111}
    assert data["formal_scored_water_km2"] == data["test_training_updates"] == 0
    assert data["updates_per_arm"] == 300 and data["new_fit_arms"] == 6
    for _, label in data["calibration"].items():
        for site in label["validation"].values():
            for budget in (0, 5, 10):
                row = site["locked"][f"fpr{budget}"]
                assert row["fp"] <= row["explicit_nonships"] * budget // 100
            selected = site["locked"]["joint90_80"]
            if selected is not None:
                assert selected["tp"] >= 9 * selected["fp"]
                assert selected["tp"] * 5 >= 4 * selected["ships"]
    for kind, dims in (("average", 2), ("zero", 9)):
        for arm, slots in (("all", 86), ("tail", 30), ("random", 30)):
            training = data["training_audit"][f"{kind}_{arm}"]
            assert training["effective_rank"] == dims
            assert all(x["backprop_negative_slots"] == slots for x in training["checkpoints"].values())


def verify_replay(replay, calibration):
    before = read(MODELS)
    assert replay["formal_scored_water_km2"] == replay["test_training_updates"] == 0
    assert replay["calibration_sha256"] == sha256((HERE / "calibration.json").read_bytes()).hexdigest()
    assert replay["calibration"] == calibration["calibration"]
    for scene, areas in replay["test"].items():
        for area, variants in areas.items():
            for center, models in variants.items():
                nominal_key = "0" if center == "1" else "1"
                for name, outcome in models.items():
                    evidence = outcome["locked"]["fpr5"]
                    paired = variants[nominal_key][name]["locked"]["fpr5"]
                    assert (evidence["ships"], evidence["explicit_nonships"]) == (paired["ships"], paired["explicit_nonships"])
                    if outcome["posthoc"] is not None:
                        post = outcome["posthoc"]["recall80"]
                        assert post["tp"] * 5 >= 4 * post["ships"]
                        assert 0 <= outcome["partial_auc_fpr5"] <= 1
                    if replay["full_prior_stream_reproduced"] and name.endswith("_legacy"):
                        old_mode = name.removesuffix("_legacy")
                        saved = before["local_scores"][scene][area][center][old_mode]["score"]
                        measured = outcome["locked"]["original_foldout_recall80"]
                        assert all(measured[k] == saved[k] for k in ("tp", "fp", "ships", "explicit_nonships"))
    if replay["full_prior_stream_reproduced"]:
        assert replay["decoded_crop_count"] == replay["eligible_crop_target"] == 220
        assert replay["prefix_sha256"] == before["prefix_sha256"]
        assert replay["decoded"] == before["decoded"]


if __name__ == "__main__":
    data = read(HERE / "calibration.json")
    verify_calibration(data)
    print("Verified equal-budget fitting counts and scene-wise calibration")
    if (HERE / "receipt.json").exists():
        result = read(HERE / "receipt.json")
        verify_replay(result, data)
        print("Verified old baseline reproduction, full-input provenance and new frozen comparisons")
