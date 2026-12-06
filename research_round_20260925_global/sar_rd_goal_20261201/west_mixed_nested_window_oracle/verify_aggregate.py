"""Reconcile the public window-support counts and oracle role ledgers."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
BILLED = ROLES[1:4]
GROUPS = ("facility_inside_50m", "facility_outside_50m")


def counts(record):
    assert set(record).issubset(ROLES)
    assert all(type(x) is int and x >= 0 for x in record.values())
    return Counter({role: record.get(role, 0) for role in ROLES})


def run(path):
    source = path.read_bytes()
    receipt = json.loads(source)
    verified_earlier = json.loads((HERE.parent / "west_mixed_32x17_spectral/verification.json").read_bytes())
    observations = receipt["observed_by_day"]
    assert set(observations) == {"20200824", "20200910"}
    assert not receipt["formal_confirmation_scored"]
    assert receipt["oracle_uses_evaluation_roles"] and receipt["historical_only"]
    assert receipt["public_waveform_read"]["selected_public_vh_members"] == 488
    assert not receipt["public_waveform_read"]["staged_waveforms"]
    baseline = receipt["baseline"]
    assert (baseline["tp"], baseline["fp"]) == (133, 207)
    assert isclose(baseline["recall"], 133/165)
    checked = {}
    for name, methods in receipt["retrospective_oracles"].items():
        coverage = Counter()
        for date, day in observations.items():
            seen = counts(day["all"][name])
            inside, outside = (counts(day[g][name]) for g in GROUPS)
            assert seen == inside + outside
            assert counts(day["population"]) == counts(baseline["days"][date])
            assert all(seen[k] <= day["population"].get(k, 0) for k in ROLES)
            if name == "strict_32x17":
                assert seen == counts(verified_earlier["supported_by_day"][date]["all_32"])
            coverage.update(seen)
        known = {}
        for label, result in methods.items():
            point = result["point"]
            total = Counter()
            for date, day in observations.items():
                seen = counts(day["all"][name])
                removed = counts(result["removed_by_original_role"][date])
                original = counts(baseline["days"][date])
                allowed = BILLED if label == "all_billed_roles" else ("explicit_nonship",)
                assert all(removed[k] == (seen[k] if k in allowed else 0) for k in ROLES)
                assert counts(point["days"][date]) == original - removed
                assert result["ship_identities"][date] == {"gained": 0, "lost": 0}
                total += original - removed
            assert counts(point["breakdown"]) == total
            charged = sum(total[k] for k in BILLED)
            confirmed = total["explicit_nonship"] + total["duplicate"]
            assert point["fp"] == charged and point["tp"] == 133
            assert result["known_nonship_plus_duplicate"] == confirmed
            assert isclose(point["precision"], 133 / (133 + charged))
            assert isclose(point["extra_per_1000_km2"], 1000 * charged / 3207.8956)
            assert isclose(result["known_per_1000_km2"], 1000 * confirmed / 3207.8956)
            known[label] = {"billed": charged, "explicit_nonship": total["explicit_nonship"],
                            "unmatched": total["unmatched"], "duplicate": total["duplicate"],
                            "joint_thresholds_in_idealized_ledger": point["accepted"]}
        checked[name] = {"coverage": {k: coverage[k] for k in ROLES}, **known}
    return {"verified": True, "conditions_checked": len(checked), "states_checked": 2*len(checked),
            "coverage_and_bounds": checked, "results_sha256": sha256(source).hexdigest(),
            "independent_waveform_reread": False, "formal_confirmation_scored": False}


if __name__ == "__main__":
    print(json.dumps(run(HERE / "results.json"), indent=2, sort_keys=True))
