"""Reconcile matched historical ships, frozen scores, and every withdrawal."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def read(name):
    return json.loads((HERE / name).read_bytes())


def checked():
    before, after = map(read, ("lock.json", "results.json"))
    assert after["lock_sha256"] == sha256((HERE / "lock.json").read_bytes()).hexdigest()
    assert before["late_read_before_lock"] is False
    result = {}
    counts = 0
    for stage, report in (("calibration", before), ("historical", after)):
        assert report["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
        assert report["selected"] == {} and report["optimization_updates"] == 0
        assert not report["formal_confirmation_scored"]
        data = report["additional"]
        assert data["windows_from_same_physical_waveform"]
        assert data["unchanged_thresholds"] == {"pooled": .94, "ridge": .70}
        branches = data["historical_rules"]
        for day, old in report["baseline"]["point"]["days"].items():
            scope = data["counts_at_each_overlap"][day]
            for role in ROLES:
                assert old.get(role, 0) == scope["observed"].get(role, 0) + scope["unmeasured"].get(role, 0)
                for cap in ("64", "32"):
                    overlap = scope["compare"][cap]
                    both, long, short = (overlap[k].get(role, 0) for k in ("both", "only_longest", "only_capped"))
                    removed = lambda arm: branches[arm]["by_day"][day]["withdrawn"].get(role, 0)
                    assert both == removed(f"agree_{cap}")
                    assert both + long == removed("either_128")
                    assert both + short == removed(f"either_{cap}")
                    assert both + long + short <= scope["observed"].get(role, 0)
        score = {}
        for name, branch in branches.items():
            point = branch["point"]
            old = report["baseline"]["point"]
            total = point["breakdown"]
            assert point["fp"] == sum(total.get(r, 0) for r in ROLES[1:4])
            assert isclose(point["precision"], point["tp"]/(point["tp"]+point["fp"]))
            for day, actual in point["days"].items():
                earlier = old["days"][day]
                record = branch["by_day"][day]
                removed = record["withdrawn"]
                assert sum(earlier.values()) == sum(actual.values()) + sum(removed.values())
                assert actual["tp"] - earlier["tp"] == record["gained"] - record["lost"]
                for role in ("explicit_nonship", "unmatched", "ignored"):
                    assert earlier.get(role, 0) == actual.get(role, 0) + removed.get(role, 0)
                counts += 1
            score[name] = [point["tp"], point["fp"], total.get("explicit_nonship", 0)]
        result[stage] = score
    assert result["historical"]["either_128"] == [136, 427, 189]
    return dict(verified=True, by_day_board_checks=counts, summary=result, formal_confirmation_scored=False)


if __name__ == "__main__":
    print(json.dumps(checked(), indent=2, sort_keys=True))
