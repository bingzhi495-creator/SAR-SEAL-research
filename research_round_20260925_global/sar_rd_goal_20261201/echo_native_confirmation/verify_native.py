"""Recount aggregate reports and exercise the retained public confirmation entry point."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from confirm_native import DAYS,HERE,PUBLIC,get,phase,prepare,save


def regression_error(current, recorded):
    if isinstance(recorded, dict):
        assert set(current)==set(recorded)
        return max((regression_error(current[k],v) for k,v in recorded.items()),default=0.)
    if isinstance(recorded,float):
        gap=abs(current-recorded)
        assert gap <= 1e-12*(1.+abs(recorded))
        return gap
    assert current==recorded
    return 0.

def verify(data,project):
    prepare(data,project)
    result=get(HERE/"results.json")
    calibration=HERE/"calibration.json"
    digest=hashlib.sha256(calibration.read_bytes()).hexdigest()
    assert digest==result["july_lock_sha256"]
    checks=Counter()
    for scope,groups in result["pooled"].items():
        for group,summary in groups.items():
            daily=[result["daily"][day][scope][group] for day in DAYS]
            assert summary["anchors"]==sum(s["candidate"]["anchors"] for s in daily)
            for name,details in summary["arms"].items():
                fixed=Counter()
                for d in daily:
                    fixed.update(d["fixed_old_first_stage"][name])
                assert fixed==details["all_outputs"]
                assert not details["ranking"]["any_joint_p90_r80_d1"]
                checks["daily_role_sums"]+=1
    old=PUBLIC/"echo_focus_guard"
    lock=get(old/"calibration.json")
    known=get(old/"results.json")
    day=DAYS[0]
    actual,_=phase.analysis(day,data,lock["original_threshold"],lock["cuts"])
    previous_error=regression_error(actual,known["daily"][day])
    checks["archived_entry_point_day_reproduced"]=1
    save(HERE/"verification.json",dict(checks=checks,calibration_sha256=digest,
         results_sha256=hashlib.sha256((HERE/"results.json").read_bytes()).hexdigest(),
         max_archived_float_gap=previous_error,matched_reference_implementations=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    verify(a.data,a.project)
