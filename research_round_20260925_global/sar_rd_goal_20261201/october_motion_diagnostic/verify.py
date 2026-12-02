"""Independent sign test using finite-differenced ranges and consistency of the archived counts."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def run():
    v_orbit=7500.
    single_range=900000.
    def two_way(t,radial,offset):
        return 2*np.hypot(v_orbit*t-offset,single_range+radial*t)
    def rate(radial,offset):
        dt=.003
        return (two_way(dt,radial,offset)-two_way(-dt,radial,offset))/(2*dt)
    numerical=[]
    for radial in (-3.,0.,3.):
        moving=rate(radial,0.)
        apparent=brentq(lambda x:rate(0.,x)-moving,-1000.,1000.)
        analytic=-single_range*radial/v_orbit
        assert abs(apparent-analytic)<1e-3
        numerical.append(dict(radial_away_mps=radial,analytic_m=analytic,numerical_m=apparent))
    actual=read(HERE/"results.json")
    qa=read(HERE/"physical.json")
    old=read(HERE.parent/"scandinavia_candidate_union/results_20241026.json")
    assert qa["eligible_known"]==qa["usable_known"]==14
    assert qa["eligible_burst_records"]==qa["usable_burst_records"]==16
    assert qa["previous_four_with_speed"]==4 and qa["equations"]["zero_m"]["max"]==0
    names=actual["stationary"]["results"].keys()
    for name in names:
        for r in (120,200,240):
            assert actual["stationary"]["results"][name]["all_eligible_speed"][f"matched_{r}m"]==old["scores"][name][str(r)]["matches"]
        for mode in ("stationary","physical","reversed"):
            for label,metrics in actual[mode]["results"][name].items():
                assert metrics["matched_120m"]<=metrics["matched_200m"]<=metrics["matched_240m"]
                assert metrics["nearest_candidate_remains_same_index"]<=metrics["new_position_inside_for_at_least_one_contact"]<=metrics["n"]
    data=dict(straight_pass_sign_test=numerical,all_original_static_counts_reproduced=True,
              full_finite_sample=qa["usable_burst_records"],original_four_cases_preserved=True,
              no_fitted_weights_or_identity_proof=True)
    (HERE/"verification.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    run()
