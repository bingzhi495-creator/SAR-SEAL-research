"""Reconcile historical search stages using only published aggregate JSON."""
from math import ceil
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
EARLY_ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", "E:/SAR/seal/research_notes/sar_rd_goal_20261201"))


def read(module, name):
    for parent in (HERE.parent, EARLY_ROOT):
        path = parent / module / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
    raise FileNotFoundError((module, name))


def denmark(day):
    source = read("scandinavia_candidate_union", f"results_{day}.json")
    rows = source["scores"]
    stages = {}
    for radius in ("120", "200", "240"):
        counts = {name: rows[name][radius]["matches"] for name in (
            "core", "classic_before", "classic_after", "cnn_after", "union_after",
            "classic_low", "cnn_low", "mixed_low")}
        assert counts["core"] == source["reference_count"]
        assert counts["union_after"] == rows["union_after"][radius]["simultaneously_feasible_with_240m_suppression"]
        stages[radius] = counts
    return dict(reference=source["reference_count"], area_km2=source["area_km2"],
                minimum_for_80=ceil(0.8 * source["reference_count"]),
                low_alarm_budget=rows["mixed_low"]["total"],
                union_candidates=rows["union_after"]["total"], stages=stages,
                nearest_union_bins_0_120_200_240_360_above=rows["union_after"]["closest_same_burst_counts_le120_le200_le240_le360_beyond"])


def west(day, geometry):
    z = read("dense_polar_channels", f"scores_{day}.json")
    scope = z["scopes"]["searchable"]
    scores = z["models"]["aligned"]["searchable"]
    ranked = scores["ranking"]
    frozen = scores["locked"]["cal_recall80"]
    geo = geometry["geometry_vs_original_score_order_per_date"][day]["searchable"]
    original = geo["hard240"]
    assert original["original_score_order_hits"] == ranked["maximum_possible_hits_at_all_emitted_calls"]
    assert original["original_score_order_hits"] == original["max_one_to_one_ship_hits"]
    assert original["ship_references"] == scope["roles"]["ship"]
    first = ranked["first_group_at_recall80"]
    return dict(area_km2=scope["area_km2"], reference=scope["roles"]["ship"],
                minimum_for_80=ceil(0.8 * scope["roles"]["ship"]), gate_m=200,
                candidates=ranked["candidates"], geometry=geo,
                frozen_july_recall80=dict(hits=frozen["tp"], benchmark_extras=frozen["fp"], roles=frozen["breakdown"]),
                retrospective_first_recall80=dict(hits=first["tp"], benchmark_extras=first["fp"]),
                other_polar_inputs_all_greedy={k:v["searchable"]["ranking"]["maximum_possible_hits_at_all_emitted_calls"] for k,v in z["models"].items()})


def main():
    geometry = read("candidate_suppression_scale", "west_africa.json")
    scale = read("rd_local_scale_rank", "pooled.json")["full_supported"]["models"]
    pooled = geometry["pooled"]["searchable"]
    out = dict(
        denmark={d:denmark(d) for d in ("20240403","20241026")},
        west_africa={d:west(d,geometry) for d in ("20200824","20200910")},
        west_combined_132_ship_extras_by_suppression={k:v["ranking"]["first_group_at_recall80"]["fp"] for k,v in pooled.items()},
        west_multiscale_rerank={k:dict(frozen_hits=v["locked"]["cal_recall80"]["tp"],
                                        frozen_extras=v["locked"]["cal_recall80"]["fp"],
                                        extras_at_132=v["ranking"]["first_group_at_recall80"]["fp"]) for k,v in scale.items()},
        october_same_grid=read("october_focus_scale","grid_crosscheck.json")["same_grid_candidates"],
        used_row_data=False, full_ocean_true_precision=None, full_ocean_true_false_alarm_density=None)
    (HERE/"counts.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
