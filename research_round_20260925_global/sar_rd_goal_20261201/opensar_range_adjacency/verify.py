"""Verify aggregation, equal feature rank and baseline reproduction without reading source waveforms."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def calibration():
    f = HERE / "calibration.json"
    data = read(f)
    assert data["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert data["train_counts"] == {"ship": 265, "explicit_nonship": 86}
    assert data["calibration_counts"] == {"ship": 87, "explicit_nonship": 111}
    assert data["shuffled_edges"] == 210 and data["shuffled_original_adjacent_edges"] == 41
    for arm, model in data["fits"].items():
        rank = 9 if arm == "baseline" else 11
        assert model["centered_rank"] == model["feature_slots"] == rank
        for scene in model["scenes"].values():
            for fp in (0, 5, 10):
                k = scene["locked"][f"fpr{fp}"]
                assert k["fp"] <= k["explicit_nonships"] * fp // 100
    return sha256(f.read_bytes()).hexdigest()


def replay():
    result = read(HERE / "receipt.json")
    prior = read(HERE.parent / "opensar_2228_targeted_intake" / "frozen_receipt.json")
    assert result["calibration_sha256"] == calibration()
    assert result["test_training_updates"] == result["formal_scored_water_km2"] == 0
    if result["full_original_stream_reproduced"]:
        assert result["decoded_crops"] == result["eligible_crops"] == 220
        for k in ("actual_compressed_bytes", "prefix_sha256", "verified_previous_prefixes", "decoded"):
            assert result[k] == prior[k]
    for scene, strata in result["test"].items():
        for area, variants in strata.items():
            for center, arms in variants.items():
                baseline = arms["baseline"]["locked"]["fpr5"]
                if result["full_original_stream_reproduced"]:
                    actual = arms["baseline"]["locked"]["original_foldout_recall80"]
                    expected = prior["local_scores"][scene][area][center]["zero"]["score"]
                    assert all(actual[k] == expected[k] for k in ("tp", "fp", "ships", "explicit_nonships"))
                for arm, model in arms.items():
                    point = model["locked"]["fpr5"]
                    assert (point["ships"], point["explicit_nonships"]) == (baseline["ships"], baseline["explicit_nonships"])
                    if arm != "baseline":
                        changed = model["fixed_fpr5_change_vs_baseline"]
                        for label, count in (("ship", "tp"), ("explicit_nonship", "fp")):
                            assert point[count] - baseline[count] == changed[label]["added"] - changed[label]["removed"]
                    q = model["within_brightness_quartile"]
                    if q["pairs"]:
                        assert abs(q["auc"] - (q["wins"] + .5*q["ties"])/q["pairs"]) <= 1e-14
    return result["decoded_crops"]


if __name__ == "__main__":
    print("Verified common control rank and locked calibration", calibration())
    if (HERE / "receipt.json").exists():
        print("Verified baseline and within-window controls across decoded crops", replay())
