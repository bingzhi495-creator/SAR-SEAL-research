"""Independently reconcile measurement and historical re-association ledgers."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE=Path(__file__).resolve().parent
R=("tp","explicit_nonship","unmatched","duplicate","ignored")
BILLED=R[1:4]


def cnt(x):
    assert set(x)<=set(R) and all(v>=0 and type(v)==int for v in x.values())
    return Counter({k:x.get(k,0) for k in R})


def read(path):
    return json.loads(path.read_bytes())


def verify():
    body=(HERE/"results.json").read_bytes()
    v=json.loads(body)
    b=(HERE/"read_budget.json").read_bytes()
    budget=json.loads(b)
    prev=read(HERE.parent/"west_mixed_existing_complement_bounds/bounds.json")
    short=read(HERE.parent/"west_mixed_cross_track_short_overlap/results.json")
    assert v["parent"]==prev["baseline"]==short["baseline"]
    assert v["protocol_sha256"]==sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert v["read_budget_sha256"]==sha256(b).hexdigest()
    assert budget["accounted_public_bytes"]<=budget["total_cap_bytes"]
    assert budget["status"]=="measured_registered_tiles" and not budget["caches_written"]
    assert v["public_vh_archive"]["selected_public_vh_members"]==488 and not v["formal_confirmation_scored"]
    common=Counter()
    arms=("same","opposite","opposite_rotated","same_or_opposite","same_or_opposite_rotated")
    for day,d in v["by_day"].items():
        assert cnt(d["total_missing"])==cnt(prev["by_day"][day]["unsupported_short"])
        typed=cnt(d["five_view_common"])
        admissible=prev["by_day"][day]["joint_available_ranges"]
        assert all(admissible[k][0]<=typed[k]<=admissible[k][1] for k in R)
        assert sum(typed.values())==v["public_repeat"][day]["complete_after_fallback"]
        common.update(typed)
        for arm in arms:
            hard,soft=cnt(d[arm]["hard"]),cnt(d[arm]["soft"])
            assert all(soft[k]<=hard[k]<=typed[k] for k in R)
        intersection,real,control=(cnt(d["hard_overlap"][n]) for n in ("both","only_opposite","only_rotated"))
        assert intersection+real==cnt(d["opposite"]["hard"])
        assert intersection+control==cnt(d["opposite_rotated"]["hard"])
        assert all(intersection[k]+real[k]+control[k]<=typed[k] for k in R)
    summary={}
    for arm,trials in v["scored"].items():
        summary[arm]={}
        for mode,paths in trials.items():
            summary[arm][mode]={}
            for path,case in paths.items():
                result=case["point"]
                total=Counter()
                for day,d in result["days"].items():
                    old=cnt(v["parent"]["days"][day])
                    new=cnt(d)
                    dropped=cnt(v["by_day"][day][arm][mode])
                    if path!="none":
                        source=short["trials"][path]["by_day"][day]["opposite"]["short_removed"]
                        dropped+=cnt(source)
                    assert sum(old.values())==sum(new.values())+sum(dropped.values())
                    assert all(old[k]==new[k]+dropped[k] for k in ("explicit_nonship","unmatched","ignored"))
                    identities=case["identity"][day]
                    assert new["tp"]-old["tp"]==identities["gained"]-identities["lost"]
                    total.update(new)
                tp,fp=total["tp"],sum(total[x] for x in BILLED)
                assert (tp,fp)==(result["tp"],result["fp"])
                assert isclose(result["recall"],tp/165) and isclose(result["precision"],tp/(tp+fp))
                assert isclose(result["extra_per_1000_km2"],1000*fp/3207.8956)
                summary[arm][mode][path]=dict(ship=tp,billed=fp,explicit_nonship=total["explicit_nonship"])
    return dict(verified=True,replayed_combinations=sum(len(paths) for t in summary.values() for paths in t.values()),
               common_five_views=dict(common),results=summary,actual_public_bytes=budget["accounted_public_bytes"],
               results_sha256=sha256(body).hexdigest(),formal_confirmation_scored=False)


if __name__=="__main__":
    print(json.dumps(verify(),indent=2,sort_keys=True))
