"""Verify the small exact joined experiment without reading geolocations or sample arrays."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE=Path(__file__).resolve().parent
R=("tp","explicit_nonship","unmatched","duplicate","ignored")
EXTRAS=R[1:4]


def c(row):
    assert set(row)<=set(R)
    assert all(isinstance(v,int) and v>=0 for v in row.values())
    return Counter({k:row.get(k,0) for k in R})


def run():
    body=(HERE/"results.json").read_bytes()
    x=json.loads(body)
    b=(HERE/"read_budget.json").read_bytes()
    budget=json.loads(b)
    old=json.loads((HERE.parent/"west_mixed_exact_cross_track_replay/results.json").read_bytes())
    spectral=json.loads((HERE.parent/"west_mixed_32x17_spectral/results.json").read_bytes())
    assert x["baseline"]==old["baseline"]==spectral["baseline"]
    assert x["read_budget_sha256"]==sha256(b).hexdigest()
    assert x["protocol_sha256"]==sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert 0<budget["accounted_public_bytes"]<=budget["total_cap_bytes"]
    assert not budget["caches_written"] and not x["formal_confirmation_scored"]
    assert not x["union_rematched"]
    assert x["public_vh_waveform_read"]==spectral["public_waveform_read"]
    observed, data={},{}
    for day,row in x["subset_by_day"].items():
        total, common=c(row["population"]),c(row["common"])
        assert all(common[k]<=total[k] for k in R)
        data[day]={"selected":sum(total.values()),"common":sum(common.values())}
    for name,trial in x["trials"].items():
        observed[name]={}
        expected_path=("common_32_and_64x33","zero","0.05") if name=="spectral_equal_5" else (
            "32_without_64x33","average","fixed")
        scope,arm,rule=expected_path
        expected=spectral["policies"][scope]["results"][arm]["branches"][rule]["point"]
        assert trial["short_alone"]==expected
        for view,v in trial["intersections"].items():
            total=Counter()
            removed=Counter()
            union_total=Counter()
            for day, rows in trial["by_day"].items():
                p=rows[view]
                a,b,join,s=(c(p[k]) for k in ("short_removed","cross_removed_in_published_full_run",
                                  "both_removed","union_original_roles"))
                mapped=c(x["subset_by_day"][day]["common"])
                assert all(join[k]<=min(a[k],b[k],mapped[k]) for k in R)
                assert all(s[k]==a[k]+b[k]-join[k] for k in R)
                assert b==c(old["by_day"][day]["arms"][view]["original_roles_below_cut_after_demotion"])
                missing=c(p["short_rejected_without_common"])
                assert all(missing[k]+join[k]<=a[k] for k in R)
                state=c(v["replayed_intersection"]["days"][day])
                before=c(x["baseline"]["days"][day])
                assert sum(state.values())+sum(join.values())==sum(before.values())
                lost=v["ship_identities"][day]
                assert state["tp"]-before["tp"]==lost["gained"]-lost["lost"]
                total.update(state)
                removed.update(join)
                union_total.update(s)
            assert union_total==c(v["union_original_roles"])
            point=v["replayed_intersection"]
            tp,fp=total["tp"],sum(total[k] for k in EXTRAS)
            assert tp==point["tp"] and fp==point["fp"]
            assert isclose(point["recall"],tp/165) and isclose(point["precision"],tp/(tp+fp))
            observed[name][view]=dict(point=[tp,fp,total["explicit_nonship"]],intersection=dict(removed),
                                     union_original_roles=dict(union_total))
    return dict(verified=True,filtered_candidates=data,joined_combinations=observed,
                accounted_public_bytes=budget["accounted_public_bytes"],results_sha256=sha256(body).hexdigest())


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
