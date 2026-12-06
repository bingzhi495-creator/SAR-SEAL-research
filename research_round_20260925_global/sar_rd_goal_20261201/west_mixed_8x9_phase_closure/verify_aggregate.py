"""Verify the independent role and support closure of the eight-pulse fit."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
R = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
QUOTAS = {"0.05", "0.1", "0.2"}


def counts(data):
    assert set(data) <= set(R)
    assert all(type(v) is int and v >= 0 for v in data.values())
    return Counter({k: data.get(k, 0) for k in R})


def run():
    fit_bytes = (HERE/"fit.json").read_bytes()
    result_bytes = (HERE/"results.json").read_bytes()
    fit, res = json.loads(fit_bytes), json.loads(result_bytes)
    upstream = json.loads((HERE.parent/"west_mixed_nested_window_oracle/results.json").read_bytes())
    assert sha256(fit_bytes).hexdigest() == res["fit_sha256"]
    assert sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest() == fit["protocol_sha256"]
    assert res["source_baseline"] == upstream["baseline"]
    assert not res["formal_confirmation_scored"] and not fit["formal_confirmation_scored"]
    assert fit["two_evaluation_acquisitions_excluded"]
    assert fit["common_objects"] == {"ship": 221, "explicit_nonship": 67}
    assert res["actual_pulses"] == 8 and res["actual_range_bins"] == 9
    support = {}
    for day, groups in res["by_scope"].items():
        for level, scope in groups.items():
            assert scope["window"] == upstream["observed_by_day"][day][level]["parent_8x9_pm1_union"]
            assert all(scope["feature"][k] <= scope["window"][k] for k in R)
        support[day] = counts(groups["all"]["feature"])
        sides = ("facility_inside_50m", "facility_outside_50m")
        assert support[day] == sum((counts(groups[g]["feature"]) for g in sides), Counter())
        assert support[day] == counts(res["by_day"][day]["support_8x9_by_role"])
    outcomes, checked = {}, 0
    for label, arm in res["results"]["eight_pulse"].items():
        assert arm["threshold"] == fit["fit"][label]["threshold"]
        assert fit["fit"][label]["selected_from_oof_ships"] >= 177
        outcomes[label] = {}
        for name, branch in arm["branches"].items():
            totals = Counter()
            point = branch["point"]
            for day, ledger in arm["by_day"].items():
                old = counts(res["source_baseline"]["days"][day])
                removed = counts(ledger["removed_by_original_role"][name])
                new = counts(point["days"][day])
                assert all(removed[k] <= support[day][k] for k in R)
                if name in QUOTAS:
                    assert sum(removed.values()) == int(float(name)*sum(support[day].values()))
                assert sum(old.values()) == sum(new.values()) + sum(removed.values())
                assert all(old[k] == new[k]+removed[k] for k in ("explicit_nonship", "unmatched", "ignored"))
                identity = branch["ship_identities"][day]
                assert new["tp"]-old["tp"] == identity["gained"]-identity["lost"]
                totals.update(new)
            tp, fp = totals["tp"], sum(totals[k] for k in R[1:4])
            assert (tp, fp) == (point["tp"], point["fp"])
            assert isclose(point["recall"], tp/165)
            assert isclose(point["precision"], tp/(tp+fp))
            assert isclose(point["extra_per_1000_km2"], 1000*fp/3207.8956)
            outcomes[label][name] = dict(tp=tp, billed=fp, explicit_nonship=totals["explicit_nonship"],
                                         accepted_in_historical_replay=point["accepted"])
            checked += 1
    return dict(verified=True, checked_scored_combinations=checked, outcomes=outcomes,
                feature_support={day: dict(val) for day,val in support.items()},
                results_sha256=sha256(result_bytes).hexdigest(), formal_confirmation_scored=False)


def repeat_fit(project, data):
    _, fit = runpy.run_path(str(HERE/"study.py"))["training"](project, data)
    fit["protocol_sha256"] = sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    independent = (json.dumps(fit, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("utf8")
    assert (HERE/"fit.json").read_bytes() == independent
    return True


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat-fit", metavar=("PROJECT", "DATA"), nargs=2, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.repeat_fit:
        result["independent_fit_byte_match"] = repeat_fit(*(p.resolve() for p in args.repeat_fit))
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_bytes(serialized.encode("utf8"))
    else:
        print(serialized, end="")

