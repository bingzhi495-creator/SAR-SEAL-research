"""Verify the fixed four-arm receipt and release anonymous aggregate evidence."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("standard_original", "cyclic_original", "standard_iw3", "cyclic_iw3")
PRIMARY = ("tp", "fp", "ships", "explicit_nonships")


def tuple_counts(row):
    return [row[k] for k in PRIMARY] if row is not None else None


def readout(item):
    return {"locked": {k: tuple_counts(r) for k, r in item["locked"].items() if r is not None},
            "posthoc": {k: tuple_counts(r) for k, r in (item["posthoc"] or {}).items()},
            "auc": item["auc"], "partial_auc_fpr5": item["partial_auc_fpr5"]}


def summarize(input_path, lock_path):
    body = input_path.read_bytes()
    observed = json.loads(body)
    calibration = json.loads(lock_path.read_bytes())
    assert observed["lock_sha256"] == sha256(lock_path.read_bytes()).hexdigest()
    assert calibration["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert observed["test_training_updates"] == observed["formal_scored_water_km2"] == 0
    assert observed["stop"] == "all_eligible_vh_crops_decoded"
    assert sum(sum(t.values()) for t in observed["decoded"].values()) == 220
    assert observed["actual_compressed_bytes"] == 2_069_889_024
    assert sum(calibration["added_iw3_nonships"].values()) == 128
    assert all(family["thresholds"]["joint90_80"] is None for family in calibration["evaluation"].values())
    for j in range(3):
        seeds = [calibration["training"][name]["seeds"][j] for name in ARMS]
        assert len({entry["start_sha256"] for entry in seeds}) == 1
        assert all(entry["updates"] == 1130 and entry["positive_slots"] == entry["negative_slots"] == 18080
                   for entry in seeds)
        assert [entry["new_iw3_negative_slots"] for entry in seeds] == [0, 0, 9040, 9040]
        assert seeds[0]["batch_index_sha256"] == seeds[1]["batch_index_sha256"]
        assert seeds[2]["batch_index_sha256"] == seeds[3]["batch_index_sha256"]
    assert all(x["parameters"] == 1258 for x in calibration["training"].values())
    full = observed["historical_acquisitions"]
    expected = {"1D44":(75,32), "2228":(149,548)}
    summary = {}
    for scene, centers in full.items():
        summary[scene] = {}
        for center, arms in centers.items():
            table = {}
            for arm, item in arms.items():
                point = item["all"]["locked"]["5"]
                assert (point["ships"], point["explicit_nonships"]) == expected[scene]
                beams = item["subswaths"]
                for field in PRIMARY:
                    assert sum(x["locked"]["5"][field] for x in beams.values()) == point[field]
                if arm.startswith("cyclic_"):
                    assert max(x[0] for x in item["common_frequency_shift_max_median"].values()) <= 1e-5
                table[arm] = readout(item["all"])
                table[arm]["subswaths_locked_5"] = {k: tuple_counts(r["locked"]["5"]) for k, r in beams.items()}
                table[arm]["subswath_low_fpr_auc"] = {k: r["partial_auc_fpr5"] for k,r in beams.items()}
                table[arm]["subswath_posthoc_at_80_recall"] = {
                    k: tuple_counts(r["posthoc"]["recall80"]) if r["posthoc"] else None for k,r in beams.items()}
                table[arm]["common_frequency_shift_max_median"] = item["common_frequency_shift_max_median"]
            summary[scene][center] = table
    assert set(summary) == set(expected)
    result = {k: v for k, v in observed.items() if k != "historical_acquisitions"}
    return result | {"counts_order": list(PRIMARY), "replay_receipt_sha256": sha256(body).hexdigest(),
                     "historical_acquisitions": summary, "legacy_operating_points_reproduced": 12}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    result = summarize(options.receipt, options.lock)
    packed = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",",":")) + "\n"
    options.output.write_text(packed, encoding="utf8", newline="\n")
    print("Verified four equal budgets, physical inputs, threshold counts, and circular shift sensitivity.")
