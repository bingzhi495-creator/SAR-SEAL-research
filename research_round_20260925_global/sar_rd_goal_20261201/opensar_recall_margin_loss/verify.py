"""Verify the pre-registered recall-margin outcomes and repeated runs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("original", "all", "lowest", "boundary", "random")
SEEDS = (271, 619, 907)
EXPECTED = {"7727": {"all": (33, 39), "IW3": (15, 38)}, "ABAE": {"all": (42, 25), "IW3": (23, 23)}}


def check(repeat):
    lock_raw = (HERE / "calibration.json").read_bytes()
    result_raw = (HERE / "receipt.json").read_bytes()
    lock, result = json.loads(lock_raw), json.loads(result_raw)
    assert lock["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert result["calibration_sha256"] == sha256(lock_raw).hexdigest()
    assert result["earlier_equal_object_evaluation_matches"]
    assert not result["author_test_accessed"]
    assert result["formal_scored_water_km2"] == result["test_training_updates"] == result["network_bytes"] == 0
    for j, seed in enumerate(SEEDS):
        records = [lock["training"][arm][j] for arm in ARMS]
        assert len({k["batch_index_sha256"] for k in records}) == 1
        assert len({k["start_sha256"] for k in records}) == 1
        assert all((k["seed"], k["updates"], k["parameters"], k["training_slots"]) ==
                   (seed, 1130, 1258, 36160) for k in records)
        assert [sum(k["ascending_positive_rank_exposures"]) for k in records] == [0,18080,4520,4520,4520]
        assert [k["negative_max_ranked_slots"] for k in records] == [0,2260,2260,2260,2260]
        assert records[2]["ascending_positive_rank_exposures"] == [1130]*4+[0]*12
        assert records[3]["ascending_positive_rank_exposures"] == [0]*2+[1130]*4+[0]*10
    tested = 0
    for mother, scopes in result["results"].items():
        for beam, centers in scopes.items():
            pos, neg = EXPECTED[mother][beam]
            for center, arms in centers.items():
                for name, item in arms.items():
                    for counts in item["locked"].values():
                        assert (counts["ships"], counts["nonships"]) == (pos,neg)
                        assert 0 <= counts["tp"] <= pos and 0 <= counts["fp"] <= neg
                    stair = item["posthoc_best_ships_at_0_1_3_known_nonships"]
                    assert sorted(stair) == stair and len(stair) == 3
                    assert not item["posthoc_joint_90_80_possible"]
                    tested += 1
    if repeat is not None:
        assert (repeat / "calibration.json").read_bytes() == lock_raw
        assert (repeat / "receipt.json").read_bytes() == result_raw
    return {"verified_scope_and_arm_records": tested,
            "calibration_sha256": sha256(lock_raw).hexdigest(),
            "anonymous_receipt_sha256": sha256(result_raw).hexdigest(),
            "repeated_full_calibration_and_replay_matched": repeat is not None}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.repeat), indent=2, sort_keys=True))
