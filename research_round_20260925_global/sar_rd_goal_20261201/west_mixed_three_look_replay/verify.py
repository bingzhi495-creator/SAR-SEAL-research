"""Reconcile anonymous withdrawals, costs, and exact historical re-matching counts."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = Path(os.environ.get("SAR_RD_PUBLIC", HERE.parent))
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def read(path):
    return json.loads(path.read_bytes())


def count(values):
    assert set(values) <= set(ROLES)
    assert all(type(v) is int and v >= 0 for v in values.values())
    return Counter(values)


def verify():
    result = read(HERE / "results.json")
    receipt = read(HERE / "read_budget.json")
    parent_dir = PUBLIC / "west_mixed_cross_track_missing_32"
    parent = read(parent_dir / "results.json")
    previous = read(parent_dir / "read_budget.json")
    short = read(PUBLIC / "west_mixed_cross_track_short_overlap/results.json")
    assert result["parent"] == parent["parent"] == short["baseline"]
    assert result["protocol_sha256"] == sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert result["read_budget_sha256"] == sha256((HERE / "read_budget.json").read_bytes()).hexdigest()
    assert receipt["status"] == "scored_registered_looks"
    assert not receipt["caches_written"] and not result["formal_confirmation_scored"]
    assert not receipt["formal_confirmation_scored"]
    assert result["open_sar_waveform_read"]["selected_public_vh_members"] == 488
    charged = receipt["inherited_public_coherence_bytes"]
    current_only = earlier_only = later_only = charged
    assert charged == previous["inherited_public_coherence_bytes"]
    previous_reads = {r["view"]: r for r in previous["reader_plans_and_receipts"]}
    assert len(receipt["reader_plans_and_receipts"]) == 6
    for item in receipt["reader_plans_and_receipts"]:
        assert item["view"].endswith(("_current", "_down1", "_down2"))
        old = previous_reads[item["view"]]
        assert item["plan"]["total_points"] == old["plan"]["total_points"]
        used = item["plan"]["metadata_network_bytes"]
        for readout in item["reads"]:
            assert readout["flight_direction"] == "DESCENDING"
            assert readout["network_bytes"] >= readout["metadata_network_bytes"]
            used += readout["network_bytes"] - readout["metadata_network_bytes"]
        charged += used
        if item["view"].endswith(("_current", "_down1")):
            earlier_only += used
        if item["view"].endswith(("_current", "_down2")):
            later_only += used
        if item["view"].endswith("_current"):
            current_only += used
    assert charged == result["current_public_bytes"] == receipt["accounted_public_bytes"]
    assert charged <= receipt["total_cap_bytes"]
    assert result["previous_public_bytes"] == previous["accounted_public_bytes"]

    support = {}
    summaries = {}
    checks = 0
    for name, arm in result["scenarios"].items():
        support[name] = sum(sum(count(d["common"]).values()) for d in arm["by_day"].values())
        for day, values in arm["by_day"].items():
            original = count(parent["by_day"][day]["total_missing"])
            ready = count(values["common"])
            assert values["previous_five_view_real_equal"] == (values["real"] == parent["by_day"][day]["same"])
            if name == "three":
                assert ready == count(parent["by_day"][day]["five_view_common"])
                assert values["previous_five_view_real_equal"]
            assert all(ready[k] <= original[k] for k in ROLES)
            both, only_real, only_rotated = (count(values["overlap"][k]) for k in
                                            ("both", "only_real", "only_rotated"))
            assert both + only_real == +count(values["real"]["hard"])
            assert both + only_rotated == +count(values["rotated"]["hard"])
            assert all((both + only_real + only_rotated)[k] <= ready[k] for k in ROLES)
        summary = {}
        for variant, cases in arm["scored"].items():
            summary[variant] = {}
            for mode, repeat in cases.items():
                summary[variant][mode] = {}
                for short_mode, scored in repeat.items():
                    if variant == "real":
                        previously_scored = parent["scored"]["same"][mode][short_mode]
                        equal = previously_scored == {k: scored[k] for k in ("point", "identity")}
                        assert scored["previous_five_view_same_equal"] == equal
                        if name == "three":
                            assert equal
                    point = scored["point"]
                    total = Counter()
                    for day, after in point["days"].items():
                        before = count(result["parent"]["days"][day])
                        after = count(after)
                        removed = count(arm["by_day"][day][variant][mode])
                        selected = count(arm["by_day"][day][variant]["hard"])
                        assert all(removed[k] <= selected[k] for k in ROLES)
                        if short_mode != "none":
                            removed += count(short["trials"][short_mode]["by_day"][day]["opposite"]["short_removed"])
                        assert sum(before.values()) == sum(after.values()) + sum(removed.values())
                        for role in ("explicit_nonship", "unmatched", "ignored"):
                            assert before[role] == after[role] + removed[role]
                        identity = scored["identity"][day]
                        assert after["tp"] - before["tp"] == identity["gained"] - identity["lost"]
                        total.update(after)
                    bills = sum(total[k] for k in ROLES[1:4])
                    assert (total["tp"], bills) == (point["tp"], point["fp"])
                    assert isclose(point["recall"], total["tp"]/165)
                    assert isclose(point["precision"], total["tp"]/(total["tp"]+bills))
                    assert isclose(point["extra_per_1000_km2"], bills*1000/3207.8956)
                    summary[variant][mode][short_mode] = [total["tp"], bills, total["explicit_nonship"]]
                    checks += 1
        summaries[name] = summary
    return dict(verified=True, combinations=checks, supported_candidates=support, counts=summaries,
                network_bytes=charged, saved_network_bytes=previous["accounted_public_bytes"]-charged,
                subsets_accounted_bytes={"current_only": current_only, "two_earlier": earlier_only,
                                        "two_later": later_only},
                formal_confirmation_scored=False, results_sha256=sha256((HERE/"results.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
