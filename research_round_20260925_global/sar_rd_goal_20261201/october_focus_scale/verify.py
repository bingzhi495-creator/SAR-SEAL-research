"""Check analytic pooling, sample opportunities, rank statistics and report conservation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compare import HERE,site_score


def main():
    ids=np.arange(57)
    starts=np.column_stack((ids,ids))
    tile=np.ones((57,12,12))
    tile[0,0,0]=144
    product=SimpleNamespace(suffix="test")
    part=SimpleNamespace(product=product,starts=starts,power=tile.mean(axis=(1,2)))
    vals={("test",tuple(o)):(float(a.max()),float(a.mean())) for o,a in zip(starts,tile)}
    real=site_score(part,ids,vals)
    assert np.isclose(real["native_peak"],10*np.log10(144))
    assert np.isclose(real["mean12_peak"],10*np.log10(287/144))
    assert np.isclose(real["native_and_mean12_target_mean"],10*np.log10((1296+143)/1296))
    assert real["frozen_peak"]==real["mean12_peak"]
    result=json.loads((HERE/"results.json").read_text())
    intake=json.loads((HERE/"intake.json").read_text())
    n=result["matched_evaluable_once"]
    assert sum(result["exclusions"].values())+n==14==intake["registered_references"]
    counts={int(k):v for k,v in result["controls_per_reference_distribution"].items()}
    assert all(19<=x<=39 for x in counts) and sum(counts.values())==n
    assert sum(k*v for k,v in counts.items())==result["retained_candidate_controls"]
    assert 0<=intake["maximum_tie_point_forward_center_discrepancy_m"]<2
    assert result["native_within_target_opportunities"]==9*12*12
    for m in result["channels"].values():
        assert m["evaluable"]==n and 0<=m["at_p_upper_le_05"]<=m["at_rank_above_50"]<=n
        assert 0<=m["median_local_rank_percent"]<=100
    for cmp in result["within_reference_rank_comparisons"].values():
        assert sum(cmp[k] for k in ("better","same","worse"))==n
        assert sum(cmp[k] for k in ("p05_both","p05_first_only","p05_second_only","p05_neither"))==n
    report=dict(native_single_pixel_and_full_cell_mean_analytic=True,same_target_area_mean_check=True,
                common_opportunity_counts_conserved=True,source_annotation_forward_residual_m=
                intake["maximum_tie_point_forward_center_discrepancy_m"],unique_references_conserved=True,
                public_aggregate_checks=True)
    (HERE/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
