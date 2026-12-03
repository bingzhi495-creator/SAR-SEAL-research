"""Compute a transport-free feasibility bound on local normalization evidence."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent/"savannah_oct08_reference_neighborhood/audit.json"

def main():
    raw=AUDIT.read_bytes()
    source=json.loads(raw)
    n=source["nearest_direct_references"]
    m=source["control_discs_per_target"]
    assert n==m["n"]==3 and source["total_control_discs"]==3
    sizes=sorted(int(m[k]) for k in ("minimum","median","maximum"))
    assert sum(sizes)==source["total_control_discs"]
    arms={}
    for key,arm in source["arms"].items():
        controls=arm["paired_z_difference"]
        assert controls["n"]==sum(x>0 for x in sizes)
        high=arm["best_z"]
        old_threshold=source["blind_candidate_z_cutoffs"][key]["twentieth_score"]
        shifts=[old_threshold-high[stat] for stat in ("maximum","median","minimum")]
        assert all(x>0 for x in shifts) and high["n"]==n
        arms[key]=dict(paired_anchors=controls["n"],
           above_matched_raw_power_median=arm["anchors_beating_matched_power_median"],
           above_matched_z_median=arm["anchors_beating_matched_z_median"],
           hypothetical_target_only_z_increase_to_old_top20=dict(zip(("minimum","median","maximum"),shifts)),
           original_top20_hit_count=source["original_blind_results_by_radius"][key]["120"]["top20"])
    result=dict(source_sha256=hashlib.sha256(raw).hexdigest(),
        measured_radar_bytes_this_analysis=0,additional_ais_bytes=0,
        original_audit_anchors=n,control_discs_per_anchor_sorted=sizes,
        idealized_pairwise_rank_resolution=[1/(x+1) if x else None for x in sizes],
        original_controls_are_unlabelled=True,
        scope="Original aggregated target discs, fixed existing Top20 cutoff. No revised ranking, candidate selection or label.",
        exactly_monotone_transform_of_every_original_score_changes_top20=False,
        arms=arms)
    path=ROOT/"guard_feasibility.json"
    with path.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,allow_nan=False,sort_keys=True,indent=2)
        stream.write("\n")

if __name__=="__main__":
    main()
