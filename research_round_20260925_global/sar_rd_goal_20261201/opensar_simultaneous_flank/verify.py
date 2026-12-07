"""Independently verify the equal-capacity flank ablations and deterministic repeat."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHAPE_ARMS = ("same_max", "same_mean", "shifted")


def verify(again):
    first = {name: (HERE / name).read_bytes() for name in ("calibration.json", "receipt.json")}
    cal, observed = (json.loads(s) for s in first.values())
    assert observed["calibration_sha256"] == sha256(first["calibration.json"]).hexdigest()
    assert cal["protocol_sha256"] == sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert observed["original_equal_object_receipt_reproduced"]
    assert not observed["author_test_accessed"]
    assert observed["formal_scored_water_km2"] == observed["network_bytes"] == observed["test_training_updates"] == 0
    assert cal["training_counts"] == {"ship":190, "old_nonship":79, "new_nonship":71}
    for index, seed in enumerate((271,619,907)):
        controls = [cal["training"][arm][index] for arm in SHAPE_ARMS]
        earlier = cal["training"]["original"][index]
        assert len({item["initial_sha256"] for item in controls}) == 1
        assert all((item["seed"],item["training_slots"],item["updates"],item["parameters"]) ==
                   (seed,36160,1130,1363) for item in controls)
        assert {item["batch_index_sha256"] for item in controls} == {earlier["batch_index_sha256"]}
        assert earlier["parameters"] == 1258
    tests = 0
    for scene, types in observed["results"].items():
        for scope, centers in types.items():
            for center, family in centers.items():
                for score in family.values():
                    expected = {k:score["locked"]["5"][k] for k in ("ships","nonships")}
                    for point in score["locked"].values():
                        assert all(point[k] == n for k,n in expected.items())
                    cap = score["posthoc_best_ships_at_0_1_3_known_nonships"]
                    assert sorted(cap) == cap and cap[-1] <= expected["ships"]
                    tests += 1
    if again:
        assert all((again/name).read_bytes() == raw for name,raw in first.items())
    return {"equal_capacity_controls_checked": len(SHAPE_ARMS),
            "fixed_outcome_records_checked": tests,
            "full_repeat_matched": bool(again),
            "digests": {name:sha256(raw).hexdigest() for name,raw in first.items()}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.repeat), indent=2, sort_keys=True))
