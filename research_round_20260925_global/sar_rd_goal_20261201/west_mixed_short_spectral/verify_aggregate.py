"""Independently check nested-aperture coverage and scored aggregate receipts."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
EXTRA = ("explicit_nonship", "unmatched", "duplicate")
POLICIES = {"same_chip_64": ("paired64", 64), "same_chip_128": ("paired128", 128),
            "all_64": ("full64", 64), "all_128": ("full128", 128), "64_only_no_128": ("only64", 64)}
QUOTAS = {"0.05", "0.1", "0.2"}


def counts(data):
    assert set(data) <= set(ROLES) and all(type(v) is int and v >= 0 for v in data.values())
    return Counter({k: data.get(k, 0) for k in ROLES})


def run():
    files = {name: (HERE / (name + ".json")).read_bytes() for name in
             ("results", "training", "training_independent", "waveform_support")}
    result, model, repeated, receipt = map(json.loads, files.values())
    previous = json.loads((HERE.parent / "west_mixed_spectral_frozen/results.json").read_bytes())
    assert result["baseline"] == previous["source_baseline"]
    assert model == repeated and files["training"] == files["training_independent"]
    assert len(model["training_by_acquisition"]) == 8
    assert result["public_waveform_read"] == receipt["public_waveform_read"]
    assert result["exact_same_source_long_short"] and not result["formal_confirmation_scored"]
    assert model["models"]["short_64"]["brightness"] == model["models"]["matched_128"]["brightness"]
    days, support, floor = result["support"], {}, {}
    for date, record in days.items():
        strata = record["support_by_scope"]
        main = {name: counts(x) for name,x in strata["all"].items()}
        base = counts(record["population"])
        for name in main:
            assert main[name] == counts(strata["facility_50m_inside"][name]) + counts(strata["facility_50m_outside"][name])
            assert main[name] == counts(receipt["by_day"][date][name])
        assert main["paired64"] == main["paired128"] == main["full128"]
        assert main["full128"] == counts(previous["by_day"][date]["support_128x33_by_role"])
        assert main["full128"] + main["only64"] == main["full64"]
        assert main["full64"] + main["neither"] == base
        assert record["independent_short_from_different_crop"] == 0
        support[date] = main
    checked = 0
    payload = {}
    for policy, (mask, width) in POLICIES.items():
        scoped = result["policy"][policy]
        expected = sum(days[d]["population"].get(k,0) - support[d][mask][k]
                       for d in days for k in ("explicit_nonship","unmatched"))
        assert scoped["actual_pulses"] == width and scoped["total_support_billed_lower_bound"] == expected
        floor[policy] = expected
        payload[policy] = {}
        model_key = "short_64" if width == 64 else "matched_128"
        for arm, arm_result in scoped["results"].items():
            assert arm_result["threshold"] == model["models"][model_key][arm]["threshold"]
            for rule, branch in arm_result["branches"].items():
                point = branch["point"]
                total = Counter()
                for date, ledger in arm_result["by_day"].items():
                    old = counts(days[date]["population"])
                    dropped = counts(ledger["removed_by_original_role"][rule])
                    new = counts(point["days"][date])
                    assert all(dropped[k] <= support[date][mask][k] for k in ROLES)
                    if rule in QUOTAS:
                        assert sum(dropped.values()) == int(float(rule) * sum(support[date][mask].values()))
                    assert sum(old.values()) == sum(new.values()) + sum(dropped.values())
                    assert all(old[k] == new[k] + dropped[k] for k in ("explicit_nonship","unmatched","ignored"))
                    identity = branch["ship_identities"][date]
                    assert new["tp"] - old["tp"] == identity["gained"] - identity["lost"]
                    total.update(new)
                tp, extra = total["tp"], sum(total[k] for k in EXTRA)
                assert (tp, extra) == (point["tp"], point["fp"])
                assert isclose(point["precision"], tp/(tp+extra)) and isclose(point["recall"], tp/165)
                assert isclose(point["extra_per_1000_km2"], 1000*extra/3207.8956) and not point["accepted"]
                if rule == "fixed":
                    payload[policy][arm] = dict(tp=tp, billed=extra, explicit_nonship=total["explicit_nonship"])
                checked += 1
    assert result["policy"]["same_chip_64"]["results"]["brightness"] == result["policy"]["same_chip_128"]["results"]["brightness"]
    total_by_domain = {mask: dict(sum((x[mask] for x in support.values()), Counter()))
                       for mask in ("full64","full128","only64","neither")}
    return dict(verified=True, identical_independent_fit=True, checked_scored_combinations=checked,
                source_sha256={n: sha256(b).hexdigest() for n,b in files.items()}, fixed=payload,
                billed_lower_bounds=floor, observed_support_by_role=total_by_domain,
                independent_waveform_reread=False, formal_confirmation_scored=False)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
