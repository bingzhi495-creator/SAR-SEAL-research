"""Reconcile released ship-event and verified-area gates without reopening raw detections."""
import argparse
from hashlib import sha256
import json
from math import comb, exp, factorial, floor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def expected_poisson_upper(events, alpha=.05):
    """Invert P(Poisson(mean) <= events) = alpha by monotone bisection."""
    def cdf(mean):
        return sum(exp(-mean)*mean**k/factorial(k) for k in range(events+1))
    lo,hi=0.,float(max(5,2*events+5))
    while cdf(hi)>alpha:
        hi*=2
    for _ in range(100):
        middle=(lo+hi)/2
        if cdf(middle)>alpha:lo=middle
        else:hi=middle
    return (lo+hi)/2


def exact_lower_rate(successes, population, alpha=.05):
    """Exact one-sided binomial lower limit for count of qualified event matches."""
    if not 0<=successes<=population or population<=0:
        raise ValueError("Invalid event denominator")
    if successes==0:return 0.
    def upper_tail(p):
        return sum(comb(population,k)*p**k*(1-p)**(population-k) for k in range(successes,population+1))
    lo,hi=0.,1.
    for _ in range(100):
        middle=(lo+hi)/2
        if upper_tail(middle)<alpha:lo=middle
        else:hi=middle
    return (lo+hi)/2


def allowed_false_alarms(tp, area):
    # P >= .90 implies FP <= floor(TP/9) exactly, including boundary.
    return min(tp//9,floor(area/1000))


def blind_constraints(alerts, area, matched):
    limit=min(alerts//10,floor(area/1000))
    minimum=alerts-limit
    return {"blind_alerts":alerts,"known_matches_as_reported":matched,
            "max_fp_if_all_alerts_determinate":limit,"required_distinct_true_ships_at_least":minimum,
            "additional_matches_to_verify_at_least":None if matched is None else max(0,minimum-matched),
            "max_reference_population_even_if_all_alerts_true":(5*alerts)//4}


def summarize(point, population, area):
    tp,extra=point["tp"],point["fp"]
    buckets=point["breakdown"]
    explicit=buckets["explicit_nonship"]
    unknown=buckets["unmatched"]
    repeat=buckets.get("duplicate",0)
    if not 0<=tp<=population or extra!=explicit+unknown+repeat:
        raise ValueError("Unreconciled published event counts")
    minimum=allowed_false_alarms(tp,area)
    return {"verified_known":tp,"counting_extra":extra,"explicit_nonship":explicit,"identity_unknown":unknown,
            "duplicate":repeat,"counting_precision":tp/(tp+extra),"reference_recall":tp/population,
            "one_sided_95_percent_reference_recall_lower_if_independent":exact_lower_rate(tp,population),
            "precision_ceiling_if_all_unknown_turn_true":(tp+unknown)/(tp+extra),
            "accepted_false_alarm_max":minimum,"must_remove_billed_extras_at_fixed_true_count":max(0,extra-minimum),
            "must_remove_explicit_nonship_alone_at_fixed_true_count":max(0,explicit-minimum),
            "must_resolve_extra_even_if_all_unknown_exempt":max(0,explicit+repeat-minimum),
            "maximum_known_ships_lost_without_replacement":tp-((4*population+4)//5),
            "point_rate_counting_extra_per_1000_km2":1000*extra/area}


def run():
    receipts = {}
    def read(path):
        b=(ROOT/path).read_bytes()
        receipts[path]=sha256(b).hexdigest()
        return json.loads(b)
    west=read("west_adaptive_full_spectrum_guard/results.json")
    source=read("west_branch_specific_native_apertures/results.json")
    mixed=read("west_mixed_three_look_replay/results.json")
    area = source["baseline"]["point"]["fp"]*1000/source["baseline"]["point"]["extra_per_1000_km2"]
    area = round(area,4)
    if area!=3207.8956 or west["formal_confirmation_scored"]:
        raise ValueError("Published historical areas or eligibility changed")
    points = {"western_pure_rd_parent":west["baseline"]["point"],
              "western_pure_rd_wide_recall":west["additional"]["old_only"]["point"],
              "western_pure_rd_two_screen_either":west["additional"]["either"]["point"],
              "western_pure_rd_long_aperture":source["additional"]["scores"]["all_longest"]["point"],
              "western_focused_revisit_fixed_average":mixed["scenarios"]["two_later"]["scored"]["real"]["hard"]["average_fixed"]["point"]}
    dev={name:summarize(v,165,area) for name,v in points.items()}
    dk=read("baltic_engineering_exposure_update/summary.json")["evaluation_qualification"]
    no=read("norway_06685c_verified_civil_match/result.json")
    wu=read("warnemunde_97af_positioned_blind_scan/results.json")
    held_kiel=read("kiel_a9f3_map_roi_support/results.json")
    x={"western_historical_only":area,
       "norway_actual_conditional":no["measured_scope_km2"],
       "denmark_44a7_scan_union":dk["denmark_exact_same_mother_conditional_union_km2"],
       "denmark_other_acquisition_april_actual_conditional":dk["april_new_groups"]["all_five_april_scanned_groups_exact_union_km2"],
       "poland_same_10db_scan_conditional":dk["poland"]["actual_conditional_km2"],
       "warnemunde_actual_conditional":wu["aperture_domain"]["intersected_water_km2"],
       "kiel_map_only_candidate":held_kiel["map_only_candidate_km2"]}
    counterfactuals={}
    for item,area_km in x.items():
        counterfactuals[item]={"scope_km2":area_km,"formal_area_km2":0,
                               "point_area_fp_limit":floor(area_km/1000),
                               "if_zero_verified_95_upper_per_1000":1000*expected_poisson_upper(0)/area_km,
                               "if_one_verified_95_upper_per_1000":1000*expected_poisson_upper(1)/area_km}
    if dk["formally_admitted_exposure_km2"]!=0 or no["formal_confirmation_scored"] or wu["formal_independently_scoreable_water_km2"]!=0:
        raise ValueError("Reassess admitted coverage before computing this historical diagnosis")
    norway_alerts = read("norway_06685c_blind_OS_CFAR/blind.json")["dedup"]["final_blind_alerts"]
    dkp = read("baltic_44a7_two_group_native_location/results.json")
    denmark_matched = dkp["joint"]["all_arms"]["matched_gate"]["all"]["radii"]["200"]["native_rectangle_midpoint"]
    pln = dk["poland"]["alarms_by_tx_clock"]
    if len(set(pln))!=1 or norway_alerts!=no["alerts"]:
        raise ValueError("Published same-mode alert summaries no longer agree")
    count_requirements = {
        "denmark_44a7":blind_constraints(denmark_matched["matched"]+denmark_matched["unresolved_alarms"],
                                        x["denmark_44a7_scan_union"],denmark_matched["matched"]),
        "poland_5996":blind_constraints(pln[0],x["poland_same_10db_scan_conditional"],None),
        "norway_06685c":blind_constraints(norway_alerts,x["norway_actual_conditional"],
                                        no["prespecified_results"]["200"]["original_all_references_matched"])}
    returns={"published_scope_sha256":receipts,"counterfactual_all_alerts_scored_constraint_by_acquisition":count_requirements,"historical_reference_vessels":165,"historical_search_km2":area,
             "historical_points":dev,"historical_tp_for_minimum_point_recall":132,
             "historical_tp_needed_for_exact_one_sided_95_percent_80p_binomial_lower_if_independent":
             next(t for t in range(132,166) if exact_lower_rate(t,165)>=.8),
             "conditional_scope_exposure_and_fp_upper_each_separately":counterfactuals,
             "min_exposure_for95_upper_at_target_km2":{k:1000*expected_poisson_upper(k) for k in (0,1,2,3,6)},
             "official_independently_scored_km2":0,"official_joint_goal_status":"unscored",
             "exposure_assumption":"one fixed model, complete verified area, homogeneous independent Poisson sensitivity only"}
    return returns


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    r=run()
    with p.parse_args().output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n")
