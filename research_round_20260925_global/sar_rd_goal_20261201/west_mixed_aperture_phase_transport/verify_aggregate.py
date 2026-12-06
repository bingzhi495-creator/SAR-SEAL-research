"""Account for measured supports, fixed points and equal-rejection controls."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
EXTRAS = ROLES[1:4]


def count(data):
    assert set(data) <= set(ROLES)
    assert all(type(val) is int and val >= 0 for val in data.values())
    return Counter({k: data.get(k, 0) for k in ROLES})


def run():
    raw = (HERE/"results.json").read_bytes()
    fit = (HERE/"fit.json").read_bytes()
    x, model = json.loads(raw), json.loads(fit)
    reference = json.loads((HERE.parent/"west_mixed_nested_window_oracle/results.json").read_bytes())
    assert sha256(fit).hexdigest() == x["fit_sha256"]
    assert model["protocol_sha256"] == sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert not x["formal_confirmation_scored"] and x["historical_only"]
    assert not model["formal_confirmation_scored"]
    assert model["common_population"] == {"ship":221, "explicit_nonship":67}
    assert model["prior_eight_fit_exact"]
    assert x["source_baseline"] == reference["baseline"]
    assert x["waveform_read"]["selected_public_vh_members"] == 488
    given = x["physical_support"]
    for date, values in given.items():
        row = reference["observed_by_day"][date]["all"]
        for n, old in (("8","parent_8x9_pm1_union"),("16","parent_16x9"),("32","parent_32x9")):
            assert count(values[n]) == count(row[old])
    output, checked = {}, 0
    for scope, aperture in x["domains"].items():
        output[scope] = {}
        expected = {d:count(vals["measured"]) for d,vals in next(iter(aperture.values()))["closure"]["by_day"].items()}
        for width, arms in aperture.items():
            output[scope][width] = {}
            for arm, readout in arms.items():
                output[scope][width][arm] = {}
                for day, row in readout["by_day"].items():
                    measure = count(row["measured"])
                    lengths = {n:count(val) for n,val in row["by_input_pulses"].items()}
                    assert measure == expected[day] == sum(lengths.values(), Counter())
                    if width != "adaptive":
                        assert measure == lengths[width]
                for rule, v in readout["points"].items():
                    total = Counter()
                    point = v["point"]
                    for day, row in point["days"].items():
                        now = count(row)
                        prior = count(x["source_baseline"]["days"][day])
                        removed = count(v["removed"][day])
                        coverage = expected[day]
                        assert all(removed[k] <= coverage[k] for k in ROLES)
                        if rule != "fixed":
                            assert sum(removed.values()) == int(float(rule)*sum(coverage.values()))
                        assert sum(now.values())+sum(removed.values()) == sum(prior.values())
                        assert all(now[k]+removed[k] == prior[k] for k in ("unmatched","explicit_nonship","ignored"))
                        identities = v["identities"][day]
                        assert now["tp"]-prior["tp"] == identities["gained"]-identities["lost"]
                        total.update(now)
                    tp, fp = total["tp"], sum(total[k] for k in EXTRAS)
                    assert (tp,fp) == (point["tp"],point["fp"])
                    assert isclose(point["recall"],tp/165)
                    assert isclose(point["precision"],tp/(tp+fp))
                    assert isclose(point["extra_per_1000_km2"],1000*fp/3207.8956)
                    output[scope][width][arm][rule] = (tp,fp,total["explicit_nonship"])
                    checked += 1
    return dict(verified=True, budget_cases_checked=checked, source_sha256=sha256(raw).hexdigest(),
                results=output, formal_confirmation_scored=False)


if __name__=="__main__":
    print(json.dumps(run(), indent=2,sort_keys=True))
