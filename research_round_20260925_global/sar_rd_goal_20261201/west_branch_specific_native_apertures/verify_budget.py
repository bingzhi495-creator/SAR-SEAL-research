"""Check the reported arithmetic, score identity and the fixed scheduling policy."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TYPES = ("tp","explicit_nonship","unmatched","duplicate","ignored")


def check():
    early = json.loads((HERE/"lock.json").read_bytes())
    late = json.loads((HERE/"results.json").read_bytes())
    assert not early["late_read_before_lock"]
    assert late["lock_sha256"] == sha256((HERE/"lock.json").read_bytes()).hexdigest()
    outcome = {}
    for name, report in (("early", early), ("late", late)):
        assert report["protocol_sha256"] == sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
        assert report["optimization_updates"] == 0 and not report["formal_confirmation_scored"]
        info = report["additional"]
        assert info["cascaded_mask_reproduced"] and not info["scientific_pulse_file_reads_reduced"]
        rows = info["operation_budget_by_day"]
        for day, rec in rows.items():
            counts = {int(n):v for n,v in rec["pulse_count_by_actual_window"].items()}
            assert rec["measured_candidates"] == sum(counts.values())
            assert rec["baseline_pool_pulse_inputs"] == rec["baseline_long_ridge_pulse_inputs"]
            assert rec["baseline_pool_pulse_inputs"]==sum(n*v for n,v in counts.items())
            assert rec["limited_pool_pulse_inputs"] == sum(min(n,64)*v for n,v in counts.items())
            count_64_rejections= sum(info["scores"]["pooled64_ridge_longest"]["by_day"][day]["withdrawn"].values())
            assert rec["long_peak_evaluations_skipped"] <= count_64_rejections
            assert rec["cascaded_long_ridge_pulse_inputs"] <= rec["baseline_long_ridge_pulse_inputs"]
        for arm, scores in info["scores"].items():
            point=scores["point"]
            assert point["fp"] == sum(point["breakdown"].get(r,0) for r in TYPES[1:4])
            for day,d in scores["by_day"].items():
                comparison=info["withdrawal_changes"][day][arm]
                old=info["scores"]["all_longest"]["by_day"][day]["withdrawn"]
                assert sum(d["withdrawn"].values()) == sum(comparison["new_only"].values()) + sum(comparison["both"].values())
                assert all(old.get(role,0)==comparison["old_only"].get(role,0)+comparison["both"].get(role,0) for role in TYPES)
                a=report["baseline"]["point"]["days"][day]
                b=point["days"][day]
                assert b["tp"]-a["tp"]==d["gained"]-d["lost"]
                assert sum(a.values())-sum(b.values())==sum(d["withdrawn"].values())
        outcome[name] = info["scores"]["pooled64_ridge_longest"]["point"]
    return {"analysis_verified":True,"receipt_sha256":sha256((HERE/"results.json").read_bytes()).hexdigest(),
            "frozen_64_longest_by_phase":outcome,"formal_confirmation_scored":False}


if __name__ == "__main__":
    print(json.dumps(check(),indent=2,sort_keys=True))
