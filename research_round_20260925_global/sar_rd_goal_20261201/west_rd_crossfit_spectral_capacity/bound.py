"""Calculate an exact common budget on the 788 original West RD alarms."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse import vstack

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC / "west_rd_crossfit_spectral_subspace"
sys.path[:0] = [str(PARENT), str(PUBLIC / "west_confirmed_nonship_score_dominance"),
                str(PUBLIC / "west_budget_score_closure")]
parent = SimpleNamespace(**runpy.run_path(str(PARENT / "study.py")))
import dominance
import closure


def bound(table, roles, day, edges, waived_rows=0):
    charged = {"known_only": ("explicit_nonship",),
               "known_and_unmatched": ("explicit_nonship", "unmatched")}
    positive = np.flatnonzero(roles == "known_ship_neighbor")
    graph = edges[positive]
    strata = [(str(d), i >= len(day)-waived_rows) for i,d in enumerate(day)]
    return {name: closure.shared_curve(
        closure.forced_sets(table, roles, strata, positive, costs), graph, budget=3)
            for name,costs in charged.items()}


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/n) for n in ("tools_local","power_rd_projection","local_rd_input","")]
    r = parent.load("rd_native_spectral_filter/rd_filter.py")
    cfar = parent.load("west_joshi_rd_cfar_baseline/cfar.py")
    ridge = parent.load("west_rd_half_local_ridge_gate/study.py")
    old = ridge.read(PARENT / "results.json")
    with patch.dict(ridge.measure.__globals__, {"half_contrast": parent.physical_readout,
        "ARMS": (*parent.ARMS,"mode_fraction","projected_center")}):
        frames, support = ridge.observations(r,cfar,data,project,r.wind["LATE"])
    original = r.engine.earlier_score.snapshot(
        r.engine.rank_inputs(ridge.marks(frames)),r.CUT,
        r.engine.SCOPES["full"][1],r.engine.SCOPES["full"][0])
    if support != old["support"] or original != old["original"]:
        raise ValueError("The preregistered candidate pool changed")
    by_day = {d:(g,h,c) for d,(g,h,_,c) in frames.items()}
    scores, roles, dates, edges = dominance.pool(by_day)
    extra = np.vstack([v[2][np.isfinite(v[2]).all(1)] for v in frames.values()])
    if len(scores) != 630 or len(extra) != len(scores):
        raise ValueError("Joint physical support changed")
    visible = dominance.matched(edges,np.ones(len(scores),dtype=bool))
    g_missing = {d:(g,h[~np.isfinite(z).all(1)]) for d,(g,h,z,_) in frames.items()}
    fixed_counts = {k:sum(row[1] == k for g,h in g_missing.values() for row in g.mark(h))
                    for k in ("explicit_nonship", "unmatched")}
    if visible != 111 or fixed_counts != {"explicit_nonship":36,"unmatched":95}:
        raise ValueError("The registered matching or no-measurement role counts changed")
    families = {"original_and_classical":scores, "add_raw_band":np.column_stack((scores,extra[:,0])),
        "add_true_projection":np.column_stack((scores,extra[:,0],extra[:,1])),
        "add_shifted_projection":np.column_stack((scores,extra[:,0],extra[:,2])),
        "add_both_projections":np.column_stack((scores,extra[:,:3]))}
    results = {key:bound(values,roles,dates,edges) for key,values in families.items()}
    missing_frames = {d:(g,h,np.zeros((len(h),1))) for d,(g,h) in g_missing.items()}
    _, missing_role, missing_day, missing_edges = dominance.pool(missing_frames)
    full_edges = vstack((edges, missing_edges),format="csr")
    n_missing = len(missing_role)
    is_ship = missing_role == "known_ship_neighbor"
    full_roles = np.r_[roles, np.where(is_ship, missing_role, "waived")]
    full_days = np.r_[dates,missing_day]
    optimistic = {}
    for name,values in families.items():
        free = np.full((n_missing,values.shape[1]),np.nan)
        free[:,0] = 0.
        full_scores = np.vstack((values,free))
        optimistic[name] = bound(full_scores,full_roles,full_days,full_edges,waived_rows=n_missing)
    full_visible = dominance.matched(full_edges,np.ones(len(full_roles),dtype=bool))
    missing_visible = dominance.matched(missing_edges,np.ones(n_missing,dtype=bool))
    if full_visible != 136:
        raise ValueError("Original high-prefix potential changed")
    return {"input_parent_sha256":ridge.digest(PARENT/"results.json"),
        "protocol_sha256":ridge.digest(HERE/"PROTOCOL_ZH.md"),"full_original_high":original,
        "visible_geometric_matches":visible,"unmeasured_extra_floor":fixed_counts,
        "geometric_matches_unmeasured_only":missing_visible,
        "geometric_matches_combined":full_visible,
        "area_budget":3,"common_support_rows":len(scores),"curves":results,
        "favorable_original_prefix_upper_with_perfect_unmeasured":optimistic,
        "formal_confirmation_scored":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    record = run(args.project,args.data)
    payload = json.dumps(record,indent=2,sort_keys=True,allow_nan=False).encode("utf8")+b"\n"
    output = HERE/"results.json"
    if args.verify:
        if output.read_bytes()!=payload:
            raise ValueError("Capacity replay differs")
        (HERE/"verification.json").write_text(json.dumps(
            {"byte_exact_results_sha256":sha256(payload).hexdigest(),
             "formal_confirmation_scored":False},indent=2)+"\n",encoding="utf8")
    else:
        with output.open("xb") as f:
            f.write(payload)


if __name__=="__main__":
    main()
