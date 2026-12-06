"""Verify custody of the frozen threshold and anonymous historical match ledgers."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def verify():
    lock, result = map(read, ("lock.json", "results.json"))
    assert result["lock_sha256"] == sha256((HERE / "lock.json").read_bytes()).hexdigest()
    assert lock["late_read_before_lock"] is False and lock["selected"] == result["selected"]
    assert lock["optimization_updates"] == result["optimization_updates"] == 0
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert lock["protocol_sha256"] == result["protocol_sha256"] == protocol
    assert not lock["formal_confirmation_scored"] and not result["formal_confirmation_scored"]
    all_checks = 0
    summaries = {}
    for tag, state in (("calibration", lock), ("historical", result)):
        baseline = state["baseline"]["point"]
        supports = state["aperture_support"]
        readings = state["additional"]["directional_readings"]
        totals = 0
        for day, row in readings.items():
            for role, values in row.items():
                assert values["read"] == sum(counts.get(role, 0) for key, counts in supports[day].items() if key != "0")
                assert values["matched_gt_crossed"] + values["matched_lt_crossed"] <= values["read"]
                totals += values["read"]
        summary = {}
        for arm, final in state["final"].items():
            selected = lock["selected"][arm]
            expected = state["baseline"] if selected is None else state["trials"][arm][selected]
            assert expected == final
            point = final["point"]
            assert point["fp"] == sum(point["breakdown"].get(k, 0) for k in ("explicit_nonship", "unmatched", "duplicate"))
            for day, record in final["identity"].items():
                after = point["days"][day]
                before = baseline["days"][day]
                assert record["gained"] - record["lost"] == after["tp"] - before["tp"]
                assert sum(before.values()) - sum(after.values()) == record["rejected"]
                assert sum(record["rejected_roles"].values()) == record["rejected"]
                all_checks += 1
            summary[arm] = (point["tp"], point["fp"], point["breakdown"].get("explicit_nonship", 0))
        for name, items in state["additional"].items():
            if name == "directional_readings":
                continue
            point = items["point"]
            for day, record in items["by_day"].items():
                assert sum(point["days"][day].values()) == sum(baseline["days"][day].values()) - record["removed"]
                assert point["days"][day]["tp"] == baseline["days"][day]["tp"] - record["lost"] + record["gained"]
            summary[name] = (point["tp"], point["fp"], point["breakdown"].get("explicit_nonship", 0))
        summaries[tag] = {"scores": summary, "common_waveform_support": totals}
    return {"verified": True, "checks": all_checks, "summary": summaries, "formal_confirmation_scored": False}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
