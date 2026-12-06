"""Recover sharp role-count overlaps at West Africa 133/207 from released receipts."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from math import ceil, floor
from pathlib import Path


ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
TYPED = ("site50", "outside50")
COUNTED = ("explicit_nonship", "unmatched", "duplicate")


def load(directory, relative):
    body = (directory / relative).read_bytes()
    return json.loads(body), {"ordinary_public_path": relative, "sha256": sha256(body).hexdigest()}


def add(ranges):
    return [sum(x[0] for x in ranges), sum(x[1] for x in ranges)]


def difference_ranges(rows, receipt):
    output = {}
    for area, typed in rows.items():
        stages = typed["stages"]
        for arm in ("local_coh12","long_coh"):
            for place in ("real","east"):
                if stages[f"{arm}_{place}_complete"] != typed["total"]:
                    raise ValueError("Both coherence arms require the same complete map support")
        shared = stages["local_coh12_shared"]
        if shared != stages["long_coh_shared"] or shared != stages["east_in_same_searched_domain"]:
            raise ValueError("Local and long coherence must share exactly the searched east-supported set.")
        short = stages["local_coh12_removed"]
        long = stages["long_coh_removed"]
        # Bounds on |short and not long| within the common support set.
        by_role = {}
        for role in ROLES:
            s, w, n = short[role], long[role], shared[role]
            if not 0 <= min(s,w) <= max(s,w) <= n:
                raise ValueError("Removal cannot exceed support.")
            by_role[role] = [max(0,s-w), min(s,n-w)]
        output[area] = by_role

    # The published added-original scope is the complement of the old shared
    # support among the original-map supported candidates. The extension therefore
    # cannot delete any additional candidate covered by the local arm.
    for role in ROLES:
        old_survivors = receipt["all_frozen"].get(role,0)
        if receipt["old_shared"][role]+receipt["added_original"][role]!=old_survivors:
            raise ValueError("Unexpected old-shared/complement split in the released receipt.")
        if receipt["released_true"][role]>receipt["added_original"][role]:
            raise ValueError("New coherence rejection cannot exceed its complement.")
    return {area: output[area] for area in TYPED}


def facility_survivors(parent_day, extended_day):
    remaining = {}
    for role in ROLES:
        near,far = [parent_day[zone]["total"][role] -
                    parent_day[zone]["stages"]["long_coh_removed"][role] for zone in TYPED]
        new = extended_day["released_true"][role]
        if near+far != extended_day["all_frozen"].get(role,0):
            raise ValueError("Old long-coherence survival by zone does not reproduce the published frozen point.")
        low = near-min(new,near)
        high = near-max(0,new-far)
        remaining[role] = {near_key:[lo,hi] for near_key,lo,hi in
                           [("site50",low,high),("outside50",near+far-new-high,near+far-new-low)]}
    return remaining


def summarize(directory, output):
    late,late_src = load(directory,"west_residual_coherence/results.json")
    early,early_src = load(directory,"west_residual_coherence/lock.json")
    strong,point_src = load(directory,"west_coherence_support_release/results.json")
    locked,lock_src = load(directory,"west_coherence_support_release/lock.json")
    typed,typed_src = load(directory,"west_residual_reference_subtypes/results.json")
    if strong["inherited_sha256"] != late_src["sha256"] or locked["inherited_sha256"] != early_src["sha256"]:
        raise ValueError("Incorrect public source lineage.")
    if late["points"]["long_coh"] != strong["points"]["frozen"] or early["points"]["long_coh"] != locked["points"]["frozen"]:
        raise ValueError("Old long coherence points do not reproduce.")
    if any(r["lost"] or r["gained"] for r in strong["identities"]["released_true"].values()):
        raise ValueError("Pre-existing reference identities should be unchanged.")
    frame = strong["points"]["released_true"]
    n,area = strong["reference_ships"],strong["area_km2"]
    if (frame["tp"],frame["fp"],n)!=(133,207,165):
        raise ValueError("Unexpected historical strong mixed baseline.")
    extra = {name:{day:difference_ranges(d,child["by_day"][day]) for day,d in parent["by_day"].items()}
             for name,parent,child in (("calibration",early,locked),("later_historical",late,strong))}
    typed_current = {day:facility_survivors(row,strong["by_day"][day]) for day,row in late["by_day"].items()}
    current_roles = {p:{k:add([row[k][p] for row in typed_current.values()]) for k in ROLES} for p in TYPED}
    if (typed["operating"]["history"]["point"]["tp"],typed["operating"]["history"]["point"]["fp"])!=(133,264):
        raise ValueError("Historical recurrence lineage differs from the strong parent.")
    recurrence=[]
    for day,source in typed["corroboration"].items():
        if day not in late["by_day"]:
            continue
        no_overlap=source["history_residual"]["union"]
        if no_overlap["explicit_nonship"]:
            raise ValueError("Previously resolved nonships must already be excluded.")
        recurrence.append(day)
    if sorted(recurrence)!=sorted(late["by_day"]):
        raise ValueError("Missing published recurrence checks for the strong historical dates.")

    near = {phase:{role:add([row["site50"][role] for row in frames.values()]) for role in ROLES}
            for phase,frames in extra.items()}
    all_year = {role:add([row[p][role] for row in extra["later_historical"].values() for p in TYPED])
                for role in ROLES}
    late_affected=[day for day, zones in extra["later_historical"].items() if any(row["tp"][1] for row in zones.values())]
    if any(frame["days"][day].get("duplicate",0) for day in late_affected):
        raise ValueError("Affected dates have duplicate candidates that may rescue a match.")
    area_budget=floor(area/1000)
    recall_min=ceil(.8*n)
    late_removed=sum(near["later_historical"][k][0] for k in COUNTED)
    hypothetical_charged=frame["fp"]-late_removed
    hypothetical_known=frame["breakdown"]["explicit_nonship"]-near["later_historical"]["explicit_nonship"][0]
    if near["calibration"]["tp"]!=[0,0] or near["later_historical"]["tp"]!=[0,0]:
        raise ValueError("Near-site restriction should preserve all original positive rows.")
    if not all(near["calibration"][k]==[0,0] for k in COUNTED):
        raise ValueError("A near-site gate with a calibration gain requires a new qualification decision.")
    remaining={
        "all_known_site50_oracle_remove_only_these": [
            frame["fp"]-current_roles["site50"]["explicit_nonship"][1],
            frame["fp"]-current_roles["site50"]["explicit_nonship"][0]],
        "local_COH12_at_known_sites_exact": {
            "historical_TP":frame["tp"],"historical_charged":hypothetical_charged,
            "historical_confirmed_nonship":hypothetical_known,
            "historical_unmatched":frame["breakdown"]["unmatched"]-near["later_historical"]["unmatched"][0],
            "historic_duplicate":frame["breakdown"]["duplicate"],
            "precision":frame["tp"]/(frame["tp"]+hypothetical_charged),
            "recall":frame["tp"]/n,"charged_per_1000_sq_km":1000*hypothetical_charged/area,
            "passes_july_nonloss_and_strict_reduction_rule":False},
        "local_COH12_unrestricted_counterfactual": {
            "historical_known_nonship_rows_removed":all_year["explicit_nonship"],
            "historical_unmatched_rows_removed":all_year["unmatched"],
            "historical_duplicate_rows_removed":all_year["duplicate"],
            "historical_ignored_rows_removed":all_year["ignored"],
            "historical_TP":frame["tp"]-all_year["tp"][0],
            "affected_dates_with_tp_removals":late_affected,
            "same_day_duplicate_rows_that_could_rescue_TP":0,
            "historical_charged": [frame["fp"]-sum(all_year[k][1] for k in COUNTED),
                                   frame["fp"]-sum(all_year[k][0] for k in COUNTED)]},
        "all_known_site50_oracle_with_every_unmatched_reclassified_as_true_ship": [
            frame["breakdown"]["explicit_nonship"]-current_roles["site50"]["explicit_nonship"][1]+frame["breakdown"]["duplicate"],
            frame["breakdown"]["explicit_nonship"]-current_roles["site50"]["explicit_nonship"][0]+frame["breakdown"]["duplicate"]],
        "previously_annotated_recurrence_or_chart_union_new_overlap":0,
    }
    result={"evidence":"historical point only, exact released aggregate and source-logic derivation, no new scoring",
            "area_km2":area,"reference_ships":n,"fixed_joint_target":{"minimum_recall_TP":recall_min,"area_charged_ceiling":area_budget},
            "strong_point":{"TP":frame["tp"],"charged":frame["fp"],"roles":frame["breakdown"],"by_day":frame["days"]},
            "additional_local_rejections_on_surviving_rows_by_day_and_location":extra,
            "remaining_typed_role_counts_by_day":typed_current,
            "remaining_typed_role_counts_pooled":current_roles,
            "counterfactuals":remaining,"ordinary_receipts":[late_src,early_src,point_src,lock_src,typed_src],
            "new_training":False,"formal_score":None}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("continuation_public",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    summarize(args.continuation_public,args.output)
