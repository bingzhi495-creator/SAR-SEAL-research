"""Check pool/score receipts and compare the alarm lists themselves without identity or coordinates."""
from pathlib import Path
import numpy as np
from rank import HERE,WORK,NAMES,CAPS,get,put,digest


def run():
    base=get(HERE/"blind.json")
    subset=get(HERE/"support_blind.json")
    primary=get(HERE/"results.json")
    sens=get(HERE/"support_results.json")
    assert primary["blind_summary_sha256"]==sens["blind_summary_sha256"]==digest(HERE/"blind.json")==subset["source_receipt"]
    assert base["rank_file_digest"]==digest(WORK/"ranking.npz") and subset["support_digest"]==digest(WORK/"common_support.npy")
    support=np.load(WORK/"common_support.npy")
    with np.load(WORK/"ranking.npz") as data:
        orders=data["ranks"]
        assert len(data["locations"])==base["fixed_candidates"]
    assert orders.shape==(len(NAMES),len(support))
    assert np.array_equal(np.sort(orders,axis=1),np.broadcast_to(np.arange(len(support)),orders.shape))
    assert int(support.sum())==subset["admitted"]==sens["candidate_count"]
    checks=0;reports={}
    for label,summary,keep in (("primary",primary,np.ones_like(support)),("common_support",sens,support)):
        reports[label]={}
        for budget in CAPS:
            top={}
            for i,name in enumerate(NAMES):
                top[name]=set(orders[i][keep[orders[i]]][:budget])
                assert len(top[name])==budget
                for cohort in ("ground","apparent"):
                    for radius in ("200","240"):
                        p=summary["results"][cohort]["budgets"][str(budget)]["methods"][name][radius]
                        assert p["missed"]+p["hits"]==summary["reference_vessels"]==14
                        assert p["unassociated_reports"]+p["hits"]==budget
                        checks+=1
            overlap={}
            for a,b in (("original_z","point_near"),("original_z","point_far"),("original_z","area_near"),
                        ("original_z","area_far"),("point_near","point_far"),("area_near","area_far"),
                        ("point_near","area_near"),("point_far","area_far")):
                overlap[a+"_vs_"+b]=len(top[a]&top[b])
            reports[label][str(budget)]=overlap
    put(HERE/"verification.json",dict(exact_candidate_permutations=len(orders),
        paired_count_conservation_checks=checks,annuli_direct_checks=base["checked_direct_annuli"],
        score_recheck_max_abs=base["maximum_direct_score_error"],alarm_location_overlap=reports))

if __name__=="__main__":
    run()

