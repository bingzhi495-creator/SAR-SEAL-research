"""Independently check the 63 replay ledgers and predeclared retention constraints."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
BILLED = ROLES[1:4]
BUDGETS = ("0.02","0.05","0.1")


def counted(data):
    assert set(data) <= set(ROLES)
    assert all(type(v) is int and v>=0 for v in data.values())
    return Counter({key:data.get(key,0) for key in ROLES})


def run():
    lock = (HERE/"lock.json").read_bytes()
    raw = (HERE/"results.json").read_bytes()
    p, r = json.loads(lock), json.loads(raw)
    old = json.loads((HERE.parent/"west_mixed_aperture_phase_transport/results.json").read_bytes())
    assert sha256(lock).hexdigest()==r["lock_sha256"]
    assert sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()==p["protocol_sha256"]
    assert r["baseline"]==old["source_baseline"]
    assert p["train_ship"]==221 and p["train_nonship"]==67 and p["early_held_count"]==8
    assert not p["late_labels_used_in_lock"] and not r["formal_confirmation_scored"]
    assert r["historical_only"] and r["public_waveform_read"]["selected_public_vh_members"]==488
    for arms in p["early_points"].values():
        for stage in arms.values():
            for policy in stage.values():
                previous=0
                for target, v in sorted(policy.items(),key=lambda x:int(x[0])):
                    assert 100*v["retained_ship"]>=221*int(target)
                    assert 0<=v["cut"]<=1 and 0<=v["retained_nonship"]<=67
                    assert v["retained_ship"]>=previous
                    previous=v["retained_ship"]
    scope={}
    for day, table in r["by_day_support"].items():
        source=old["domains"]["longest"]["adaptive"]["closure"]["by_day"][day]["by_input_pulses"]
        assert all(counted(x)==counted(source[n]) for n,x in table["by_pulses"].items())
        scope[day]=counted(table["all"])
        assert scope[day]==sum(map(counted,table["by_pulses"].values()),Counter())
    checked, summary=0,{}
    low_loss=[]
    for a, methods in r["comparison"].items():
        summary[a]={}
        for policy, points in methods.items():
            summary[a][policy]={}
            for level, record in points.items():
                pnt=record["point"]
                total=Counter()
                for day,d in pnt["days"].items():
                    after=counted(d)
                    before=counted(r["baseline"]["days"][day])
                    removed=counted(record["removed_by_role"][day])
                    assert all(removed[k]<=scope[day][k] for k in ROLES)
                    if level in BUDGETS:
                        assert sum(removed.values())==int(float(level)*sum(scope[day].values()))
                    assert sum(before.values())==sum(after.values())+sum(removed.values())
                    assert all(before[k]==removed[k]+after[k] for k in ("explicit_nonship","unmatched","ignored"))
                    identifiers=record["identities"][day]
                    assert after["tp"]-before["tp"]==identifiers["gained"]-identifiers["lost"]
                    total.update(after)
                tp=total["tp"]
                fp=sum(total[k] for k in BILLED)
                assert (tp,fp)==(pnt["tp"],pnt["fp"])
                assert isclose(pnt["recall"],tp/165) and isclose(pnt["precision"],tp/(tp+fp))
                assert isclose(pnt["extra_per_1000_km2"],1000*fp/3207.8956)
                st=dict(tp=tp,billed=fp,explicit_nonship=total["explicit_nonship"],
                        lost=sum(z["lost"] for z in record["identities"].values()))
                summary[a][policy][level]=st
                if tp>=132:
                    low_loss.append(dict(arm=a,policy=policy,level=level,**st))
                checked+=1
    return dict(verified=True,verified_cases=checked,common_reference_support={d:dict(v) for d,v in scope.items()},
                compatible_recall=sorted(low_loss,key=lambda r:(r["billed"],-r["tp"],r["explicit_nonship"])),
                summary=summary, result_sha256=sha256(raw).hexdigest(),formal_confirmation_scored=False)


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
