"""Validate the published aggregate ledgers without downloading the source arrays."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("brightness", "zero", "average")


def read(name):
    return json.loads((HERE / name).read_bytes())


def auc(row, wins="ship_higher"):
    if not row["pairs"]:
        assert row["auc"] is None
    else:
        assert abs((row[wins] + 0.5 * row["ties"]) / row["pairs"] - row["auc"]) < 1e-14


def verify_fixed():
    data = read("receipt.json")
    assert data["expected_eligible_crops"] == 220
    assert data["formal_scored_water_km2"] == data["training_updates"] == 0
    assert data["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert data["decoded_eligible_crops"] == sum(
        sum(crops.values()) for crops in data["decoded_eligible_crops_by_scene_and_swath"].values())
    for scene in data["distinct_object_concordance"].values():
        for shift in ("0", "1"):
            for bucket in scene.values():
                test = bucket[shift]
                for subset in ("nominal", "complete_nominal", "complete_adjusted"):
                    pair = test[subset]
                    assert pair["pairs"] == pair["ships"] * pair["explicit_nonships"]
                    auc(pair)
                auc(test["identical_burst_pairs"], wins="wins")
            same = scene["all"][shift]["identical_burst_pairs"]
            for field in ("pairs", "wins", "ties", "groups"):
                assert same[field] == sum(scene[k][shift]["identical_burst_pairs"][field] for k in ("1", "2", "3"))
    return data["decoded_eligible_crops"]


def verify_frozen():
    data = read("frozen_receipt.json")
    expected = read("../rd_disjoint_spectral_rank/lock.json")
    assert data["formal_scored_water_km2"] == data["test_training_updates"] == 0
    assert data["protocol_sha256"] == sha256((HERE / "FROZEN_PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert data["expected_crops"] == 220
    for mode in MODES:
        base, replay = expected["model"][mode], data["locked_models"][mode]
        assert replay["sha256"] == base["model_parameters_sha256"] and replay["threshold"] == base["threshold"]
        assert replay["training_oof"]["tp"] == 212 and replay["training_oof"]["ships"] == 265
        assert replay["training_oof"]["explicit_nonships"] == 86
    for scene, groups in data["local_scores"].items():
        for zone, center in groups.items():
            for shift, models in center.items():
                before = models["brightness"]["score"]
                for mode in MODES:
                    score = models[mode]["score"]
                    rank = models[mode]["rank"]
                    assert (score["ships"], score["explicit_nonships"]) == (before["ships"], before["explicit_nonships"])
                    assert score["tp"] + score["fn"] == score["ships"]
                    assert 0 <= score["fp"] <= score["explicit_nonships"]
                    assert rank["pairs"] == score["ships"] * score["explicit_nonships"]
                    auc(rank, wins="wins")
                    if mode != "brightness":
                        delta = models[mode]["fixed_threshold_vs_brightness"]
                        assert score["tp"] - before["tp"] == delta["1"]["gained"] - delta["1"]["lost"]
                        assert score["fp"] - before["fp"] == delta["0"]["gained"] - delta["0"]["lost"]
                    paired = center["1" if shift == "0" else "0"][mode]["score"]
                    assert (score["ships"], score["explicit_nonships"]) == (paired["ships"], paired["explicit_nonships"])
    return {scene: sum(crops.values()) for scene, crops in data["decoded"].items()}


if __name__ == "__main__":
    print(f"Verified fixed local contrast ledger, {verify_fixed()} decoded crops")
    if (HERE / "frozen_receipt.json").is_file():
        print(f"Verified frozen feature and threshold ledger, {verify_frozen()} decoded crops")
