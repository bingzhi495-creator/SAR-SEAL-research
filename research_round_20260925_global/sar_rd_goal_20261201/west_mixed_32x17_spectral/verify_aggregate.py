"""Verify the 32-by-17 development receipts using only ordinary public aggregates."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
EXTRAS = ("explicit_nonship", "unmatched", "duplicate")
SCOPES = ("all_32", "32_without_64x33", "common_32_and_64x33")
ARMS = ("brightness", "zero", "average")
DAYS = ("20200824", "20200910")
QUOTAS = {"0.05", "0.1", "0.2"}


def counts(data):
    assert set(data) <= set(ROLES)
    assert all(type(value) is int and value >= 0 for value in data.values())
    return Counter({role: data.get(role, 0) for role in ROLES})


def validate_support(result, receipt, prior):
    assert result["by_day"] == receipt["by_day"]
    assert tuple(result["by_day"]) == DAYS
    support = {}
    for date, record in result["by_day"].items():
        scopes = record["by_scope"]
        population = counts(record["population"])
        total = scopes["all"]
        for name, raw in total.items():
            inside = counts(scopes["facility_inside_50m"][name])
            outside = counts(scopes["facility_outside_50m"][name])
            assert counts(raw) == inside + outside
        for group, masks in scopes.items():
            initial = prior["by_day"][date][group]["windows"]
            short, short_only, shared = (counts(masks[name]) for name in SCOPES)
            strict = counts(masks["all_64x33"])
            long_only = counts(masks["64x33_without_32"])
            assert short == counts(initial["32x17"]["stage_pass"]["accepted"]) == shared + short_only
            assert strict == counts(initial["64x33"]["stage_pass"]["accepted"]) == shared + long_only
            if group == "all":
                assert short + long_only + counts(masks["neither"]) == population
        support[date] = {name: counts(total[name]) for name in SCOPES}
    return support


def check_branch(branch, rule, arm_result, scope, support, populations, area):
    point = branch["point"]
    totals = Counter()
    for date in DAYS:
        dropped = counts(arm_result["by_day"][date]["removed_by_original_role"][rule])
        measured = support[date][scope]
        new = counts(point["days"][date])
        old = populations[date]
        assert all(dropped[k] <= measured[k] for k in ROLES)
        if rule in QUOTAS:
            assert sum(dropped.values()) == int(float(rule) * sum(measured.values()))
        assert sum(old.values()) == sum(new.values()) + sum(dropped.values())
        assert all(old[k] == new[k] + dropped[k] for k in ("explicit_nonship", "unmatched", "ignored"))
        identity = branch["ship_identities"][date]
        assert new["tp"] - old["tp"] == identity["gained"] - identity["lost"]
        totals.update(new)
    tp, extra = totals["tp"], sum(totals[k] for k in EXTRAS)
    assert (tp, extra) == (point["tp"], point["fp"])
    assert isclose(point["precision"], tp / (tp + extra))
    assert isclose(point["recall"], tp / 165)
    assert isclose(point["extra_per_1000_km2"], 1000 * extra / area)
    assert not point["accepted"]
    return dict(tp=tp, billed=extra, explicit_nonship=totals["explicit_nonship"])


def run():
    names = ("results", "waveform_support", "training", "training_independent")
    files = {name: (HERE / (name + ".json")).read_bytes() for name in names}
    result, receipt, model, independent = (json.loads(files[name]) for name in names)
    prior = json.loads((HERE.parent / "west_mixed_spectral_support_causes/results.json").read_bytes())
    earlier = json.loads((HERE.parent / "west_mixed_spectral_frozen/results.json").read_bytes())
    assert files["training"] == files["training_independent"] and model == independent
    assert len(model["original_long_training_cohort"]) == 8
    assert result["baseline"] == earlier["source_baseline"]
    assert (result["baseline"]["tp"], result["baseline"]["fp"]) == (133, 207)
    assert result["public_waveform_read"] == receipt["public_waveform_read"]
    assert result["historical_only"] and not result["formal_confirmation_scored"]
    assert not receipt["formal_confirmation_scored"] and not model["formal_confirmation_scored"]
    support = validate_support(result, receipt, prior)
    populations = {date: counts(result["by_day"][date]["population"]) for date in DAYS}
    counts_by_policy, floors, checked = {}, {}, 0
    assert set(result["policies"]) == set(SCOPES)
    for scope, data in result["policies"].items():
        assert (data["actual_pulses"], data["actual_slant_columns"], data["minimum_retained_ships"]) == (32, 17, 132)
        floor = sum(populations[date][role] - support[date][scope][role] for date in DAYS
                    for role in ("explicit_nonship", "unmatched"))
        assert data["total_support_billed_lower_bound"] == floor
        floors[scope] = floor
        counts_by_policy[scope] = {}
        assert set(data["results"]) == set(ARMS)
        for arm, arm_result in data["results"].items():
            assert arm_result["threshold"] == model["models"]["short_32"][arm]["threshold"]
            assert set(arm_result["branches"]) == (QUOTAS | {"fixed"})
            counts_by_policy[scope][arm] = {}
            for rule, branch in arm_result["branches"].items():
                counts_by_policy[scope][arm][rule] = check_branch(
                    branch, rule, arm_result, scope, support, populations, 3207.8956)
                checked += 1
    return dict(verified=True, checked_scored_combinations=checked, fitted_models_identical=True,
                supported_by_day={date: {scope: dict(value) for scope, value in masks.items()}
                                  for date, masks in support.items()},
                outcomes=counts_by_policy, billed_lower_bounds=floors,
                source_sha256={name: sha256(data).hexdigest() for name, data in files.items()},
                independent_waveform_reread=False, formal_confirmation_scored=False)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
