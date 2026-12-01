"""Reconcile per-day matched reference counts and published spatial denominators."""
from pathlib import Path
import json
import os

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",str(HERE.parent)))
data=json.loads((HERE/"results.json").read_bytes())
all_pairs=0
samples=0
error=0.
for day,d in data["dates"].items():
    scopes=json.loads((ROOT/"multidate_dense_control"/("scores_"+day+".json")).read_bytes())["scopes"]
    assert scopes==d["earlier_registered_scope_areas_and_counts"]
    for role in ("ship","nonship","uncertain"):
        assert d["domains"]["external"]["references"][role]["count"]==scopes["external_supported"]["roles"][role]
        assert sum(v["references"][role]["count"] for v in d["domains"].values())==scopes["full_supported"]["roles"][role]
    for v in d["domains"].values():
        for role,ref in v["references"].items():
            assert sum(ref["measure_status"].values())==sum(ref["confidence"].values())==ref["count"]
        for metric,match in v["matching"].items():
            assert match["pairs"]==match["max_without_reuse"]<=min(match["ships_with_any_candidate"],match["nonships_with_any_candidate"])
            assert match["pairs"]==sum(match["ship_confidence"].values())==sum(match["nonship_confidence"].values())
            assert match["vv_ship_greater"]+match["vv_ties"]<=match["pairs"]
            if metric=="box" and match["pairs"]:
                assert match["matched_author_size_ratio_quartiles"][-1]<=1.5
            all_pairs+=1
    audit=d["measured_charts"]
    samples+=audit["independent_bilinear_checks"]
    error=max(error,audit["max_relative_bilinear_error"])
for area,entries in data["pooled"].items():
    for k,v in entries.items():
        for name in ("pairs","vv_ship_greater","vv_ties","residual_ship_greater"):
            assert sum(d["domains"][area]["matching"][k][name] for d in data["dates"].values())==v[name]
assert samples>0 and error<1e-6
out=dict(date_domain_matching_configurations=all_pairs,all_date_group_counts_reconciled=True,
         original_spatial_denominators_reproduced=True,independent_bilinear_values=samples,max_relative_error=error,
         maximum_cardinality_double_checked_in_measure=True,pooled_counts_equal_sum_of_date_specific_matches=True)
(HERE/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")