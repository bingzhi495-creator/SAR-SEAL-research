"""Check the public spectral replay without loading individual signals or identities."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
EXTRA = ("explicit_nonship", "unmatched", "duplicate")
ARMS = ("brightness", "zero", "average")
QUOTAS = {"0.05", "0.1", "0.2"}
N, AREA = 165, 3207.8956


def require(condition, label):
    if not condition:
        raise ValueError(label)


def role_counts(row):
    require(not (set(row) - set(ROLES)) and all(type(v) is int and v >= 0 for v in row.values()), "role counts")
    return Counter({k: row.get(k, 0) for k in ROLES})


def run():
    files = {name: (HERE / (name + ".json")).read_bytes() for name in
             ("results", "training", "fit_verification", "waveform_support")}
    result, training, independent, support = (json.loads(files[k]) for k in files)
    base = json.loads((HERE.parent / "west_mixed_exact_cross_track_replay/baseline.json").read_bytes())
    old = base["phases"]["historical"]
    require(result["source_baseline"] == old["baseline"], "published operating point")
    require(files["training"] == files["fit_verification"] and training == independent, "separately reconstructed fit")
    require(result["public_waveform_read"] == support["read_receipt"], "independent waveform ledger")
    require(result["public_waveform_read"]["selected_public_vh_members"] == 488
            and result["public_waveform_read"]["staged_waveforms"] is False, "waveform scope")
    require(len(training["training_by_acquisition"]) == 8 and len(training["excluded_by_acquisition"]) == 2
            and set(training["training_by_acquisition"]).isdisjoint(training["excluded_by_acquisition"]),
            "joint acquisition isolation")
    for payload in (result, training, support):
        require(payload["formal_confirmation_scored"] is False, "unscored engineering state")
    total_support = Counter()
    outside = Counter()
    for d, day in result["by_day"].items():
        population = role_counts(day["population"])
        kept = role_counts(day["support_128x33_by_role"])
        missing = role_counts(day["unsupported"])
        require(kept + missing == population == old["by_day"][d]["counts"], "cohort partition")
        require(kept == support["by_day"][d]["available_128x33"] and sum(population.values())
                == support["by_day"][d]["population"], "waveform common support")
        for level in ("population", "support_128x33"):
            strata = sum((role_counts(x[level]) for x in day["scopes"].values()), Counter())
            require(strata == (population if level == "population" else kept), "facility partition")
        require(day["unsupported_billed_lower_bound"] == missing["explicit_nonship"] + missing["unmatched"],
                "area charge outside support")
        total_support.update(kept)
        outside.update(missing)
    floor = outside["explicit_nonship"] + outside["unmatched"]
    require(floor == result["unsupported_billed_lower_bound"], "pooled lower bound")
    branches = 0
    fixed = {}
    for regime, model in result["results"].items():
        require(set(model) == set(ARMS), "prespecified models")
        fixed[regime] = {}
        for arm, trial in model.items():
            require(trial["threshold"] == training["models"][regime][arm]["threshold"], "locked threshold")
            if regime == "held_dates":
                require(training["models"][regime][arm]["selected_from_oof_ships"] == 177, "eight-scene cutoff")
            require(set(trial["branches"]) == QUOTAS | {"fixed"}, "prespecified scoring branches")
            for rule, branch in trial["branches"].items():
                point = branch["point"]
                pooled = Counter()
                for day, by_day in trial["by_day"].items():
                    prior = role_counts(result["by_day"][day]["population"])
                    support_d = role_counts(result["by_day"][day]["support_128x33_by_role"])
                    taken = role_counts(by_day["removed_by_original_role"][rule])
                    current = role_counts(point["days"][day])
                    identities = branch["ship_identities"][day]
                    require(all(taken[k] <= support_d[k] for k in ROLES), "only supported alarms may change")
                    if rule in QUOTAS:
                        require(sum(taken.values()) == int(float(rule) * sum(support_d.values())), "matched deletion quota")
                    require(sum(taken.values()) + sum(current.values()) == sum(prior.values()), "alarm conservation")
                    require(all(taken[k] + current[k] == prior[k] for k in ("explicit_nonship", "unmatched", "ignored")),
                            "reference-independent role conservation")
                    require(current["tp"] - prior["tp"] == identities["gained"] - identities["lost"],
                            "identity delta and score agree")
                    pooled.update(current)
                tp, fp = pooled["tp"], sum(pooled[k] for k in EXTRA)
                require(pooled == role_counts(point["breakdown"]) and tp == point["tp"] and fp == point["fp"], "pooled score")
                require(isclose(point["precision"], tp/(tp+fp)) and isclose(point["recall"], tp/N)
                        and isclose(point["extra_per_1000_km2"], 1000*fp/AREA)
                        and point["accepted"] is False, "engineering rule")
                if rule == "fixed":
                    fixed[regime][arm] = dict(tp=tp, fp=fp, explicit_nonship=pooled["explicit_nonship"])
                branches += 1
    return dict(verified=True, independent_signal_reread=False, effectively_repeated_original_fit=True,
                source_sha256={k: sha256(v).hexdigest() for k, v in files.items()}, checked_branches=branches,
                common_support_by_role=dict(total_support), unsupported_charge_floor=floor, fixed=fixed,
                formal_confirmation_scored=False)


if __name__ == "__main__":
    receipt = run()
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
