"""Check equal inherited exposures, blind calibration and held aggregate closure."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


ARMS = ("original", "equal_mother", "sqrt_mother", "equal_object")
SEEDS = (271, 619, 907)
STEPS = 1130
EXPECTED = {"7727": {"IW3": (15, 38), "all": (33, 39)},
            "ABAE": {"IW3": (23, 23), "all": (42, 25)}}


def verify(folder):
    protocol = Path(__file__).with_name("PROTOCOL_ZH.md").read_bytes()
    calibration_bytes = (folder / "calibration.json").read_bytes()
    calibration = json.loads(calibration_bytes)
    receipt = json.loads((folder / "receipt.json").read_bytes())
    assert sha256(protocol).hexdigest() == calibration["protocol_sha256"]
    assert sha256(calibration_bytes).hexdigest() == receipt["calibration_sha256"]
    assert not calibration["holds_scored_before_calibration_write"]
    assert len(calibration["training_mothers"]) == 8 and not set(calibration["training_mothers"]) & EXPECTED.keys()
    assert not any(any(row.values()) for row in calibration["source_geometry"].values())
    assert calibration["training_counts"] == {"ship": 190, "old_nonship": 79, "new_nonship": 71}
    assert sum(calibration["new_by_mother"].values()) == 71
    assert calibration["validation"] == {"ships": 87, "nonships": 111, "IW3_nonships": 0}
    donor_slots = {name: 0 for name in ARMS}
    matched_scopes = 0
    for i, seed in enumerate(SEEDS):
        traces = [calibration["training"][arm][i] for arm in ARMS]
        assert len({r["start_sha256"] for r in traces}) == 1
        assert len({r["batch_index_sha256"] for r in traces}) == len(ARMS)
        assert all((row["seed"], row["updates"], row["parameters"]) == (seed, STEPS, 1258) for row in traces)
        exposures = [row["slots_by_mother_and_origin"] for row in traces]
        assert all(row["original_ship"] == exposures[0]["original_ship"] for row in exposures)
        assert sum(exposures[0]["original_ship"].values()) == 16 * STEPS
        assert all(row["original_nonship"] == exposures[1]["original_nonship"] for row in exposures[1:])
        assert all(sum(row["original_nonship"].values()) + sum(row["added"].values()) == 16 * STEPS for row in exposures)
        assert sum(exposures[0]["added"].values()) == 0
        assert all(sum(row["added"].values()) == 8 * STEPS for row in exposures[1:])
        for arm, exposure in zip(ARMS, exposures, strict=True):
            donor_slots[arm] += sum(exposure["added"].values())
    for arm in calibration["thresholds"].values():
        assert arm["thresholds"]["1"] >= arm["thresholds"]["3"] >= arm["thresholds"]["5"]
        for mother, rates in arm["per_validation_mother"].items():
            assert mother in {"CD9E", "710B"}
            for level, tally in rates.items():
                assert tally["fp"] <= int(level) * tally["nonships"] // 100
    for mother, by_swath in receipt["results"].items():
        for swath, centers in by_swath.items():
            assert set(centers) == {"0", "1"}
            for arms in centers.values():
                reference = arms["original"]["locked"]["5"]
                for name, result in arms.items():
                    assert 0 <= result["partial_auc_fpr5"] <= 1
                    for status in result["locked"].values():
                        assert (status["ships"], status["nonships"]) == EXPECTED[mother][swath]
                        assert status["tp"] <= status["ships"] and status["fp"] <= status["nonships"]
                    assert result["posthoc_recall80"]["tp"] * 5 >= EXPECTED[mother][swath][0] * 4
                    for column, role in (("tp", "ship"), ("fp", "nonship")):
                        change = result["paired_change_vs_original_fpr5"][role]
                        assert change["gain"] - change["loss"] == result["locked"]["5"][column] - reference[column]
                    if name in ARMS:
                        assert {int(x) for x in result["seed_pauc_fpr5"]} == set(SEEDS)
                    matched_scopes += 1
    assert receipt["formal_scored_water_km2"] == receipt["network_bytes"] == receipt["test_training_updates"] == 0
    assert not receipt["author_test_accessed"]
    return {"verification_passed": True, "locked_scopes_checked": matched_scopes,
            "total_added_exposures_across_seeds": donor_slots}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2, sort_keys=True))
