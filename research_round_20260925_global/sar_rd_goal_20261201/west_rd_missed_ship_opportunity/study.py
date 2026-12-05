"""Audit how many missed West identities the verified fixed pool can recover."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_old_support", PUBLIC / "west_rd_exponent_agreement/study.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
shared, base = prior.shared, prior.base
WIDTHS = (0., .125, .25, .5, 1., 2.)
FILES = ("lock.json", "results.json")


def maximum(graph, mask, ship_keys):
    ship = {ref: col for col, ref in enumerate(sorted(ship_keys))}
    rows, cols = [], []
    eligible = np.flatnonzero(mask)
    for i, row in enumerate(eligible):
        for key in graph.neighbors[row][0]:
            if key in ship:
                rows.append(i)
                cols.append(ship[key])
    edges = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(eligible), len(ship)))
    return int(np.count_nonzero(maximum_bipartite_matching(edges, perm_type="column") >= 0))


def potential(graph, mask, ships):
    return dict(distinct_references=len(graph.potential(np.flatnonzero(mask)) & ships),
                one_to_one=maximum(graph, mask, ships))


def check():
    g = SimpleNamespace(neighbors=[([1, 2], "unmatched"), ([1], "unmatched"), ([], "explicit_nonship")])
    assert maximum(g, np.array([True, False, True]), {1, 2}) == 1
    assert maximum(g, np.ones(3, dtype=bool), {1, 2}) == 2
    assert maximum(g, np.array([False, True, True]), {2}) == 0


def frame_report(graph, scores, supported, raw, ready, cut):
    above = scores[:, 0] >= cut
    classified = graph.mark(scores)
    baseline_hits = {key for score, role, key, _ in classified if score >= cut and role == "tp"}
    missing = graph.ship_ids - baseline_hits
    all_candidates = np.ones(len(scores), dtype=bool)
    high_possible = graph.potential(np.flatnonzero(above))
    full_possible = graph.potential(np.flatnonzero(all_candidates))
    upper = {name: potential(graph, mask, missing)
             for name, mask in (("any_old_candidate", all_candidates), ("any_old_low_candidate", ~above),
                                ("below_with_old_model_support", ~above & ready), ("measured_short_vh", ~above & raw),
                                ("common_model_support", ~above & supported))}
    roles = np.array([row[1] if not row[0] else "can_match_ship" for row in graph.neighbors])
    weak = []
    for ship in missing:
        close = np.array([ship in row[0] for row in graph.neighbors])
        available = close & supported & ~above
        if available.any():
            weak.append(float(cut - scores[available, 0].max()))
    result = dict(ship_references=len(graph.ship_ids), original_hits=len(baseline_hits),
                  missed_count=len(missing), missed_without_proposals=len(missing - full_possible),
                  missed_with_only_below_cut=len((missing & full_possible) - high_possible),
                  missed_with_above_cut_competition=len(missing & high_possible),
                  original_above_cut_one_to_one=maximum(graph, above, graph.ship_ids),
                  full_pool_one_to_one=maximum(graph, all_candidates, graph.ship_ids),
                  missing_recovery_support=upper,
                  rescue_margin_quantiles=np.quantile(weak, [0, .25, .5, .75, 1]).tolist() if weak else None,
                  coverage=dict(candidates=len(scores), old_model=int(ready.sum()), raw_vh=int(raw.sum()),
                                jointly_supported=int(supported.sum()), listed_at_original_cut=int(above.sum()),
                                jointly_supported_at_original_cut=int((above & supported).sum())))
    grids = {}
    for width in WIDTHS:
        can_raise = ~above & supported & (scores[:, 0] + width >= cut)
        always_appears = above & ((~supported) | (scores[:, 0] - width >= cut))
        fixed = Counter(roles[always_appears])
        grids[str(width)] = dict(
            amount=width, new_recovery=potential(graph, can_raise, missing),
            invariant_explicit_nonships=int(fixed["explicit_nonship"]),
            invariant_unassociated_no_ship=int(fixed["unmatched"]))
    result["fixed_threshold_envelope"] = grids
    return result, dict(graph=graph, scores=scores[:, 0], supported=supported, above=above, roles=roles)


def any_threshold(frames, width, budget, charge):
    fixed = []
    maxima = {}
    for day, d in frames.items():
        score, above, supported = d["scores"], d["above"], d["supported"]
        lower = score - width*(above & supported)
        upper = score + width*(~above & supported)
        fixed.extend(lower[np.isin(d["roles"], charge)])
        maxima[day] = upper
    if len(fixed) <= budget:
        floor = -np.inf
    else:
        floor = float(np.nextafter(np.sort(fixed)[::-1][budget], np.inf))
    return dict(required_threshold_gt_fourth_minimum=float(np.nextafter(floor, -np.inf)) if np.isfinite(floor) else None,
                optimistic_one_to_one=sum(maximum(d["graph"], maxima[day] >= floor, d["graph"].ship_ids)
                                         for day, d in frames.items()))


def run(project, data, output):
    check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    core, raw_training, ids, labels, _ = base.prepare_training(r, project, data)
    core.finish(np.vstack([raw for _, raw in raw_training]), ids, labels)
    import study_local as local

    ordinary, ordinary_fit = local.train(data, project)
    local_lock = base.read(base.confirm.LOCAL / "lock.json")
    assert ordinary_fit == local_lock["fit"]
    parent = base.read(base.neighbors.CONFIRM / "lock.json")["bases"]["local"]
    inherited = parent["methods"]["aligned_global"]["chosen"]
    cut = parent["frozen_threshold"]
    base_lock = base.read(PUBLIC / "west_rd_weak_positive_pair_weight/lock.json")
    strict = base_lock["methods"]["baseline"]["selected_strict"]["cal_strict"]["threshold"]
    local_width = local_lock["selected"]["all_local"]["cal_recall80"]["strength"]
    ordinary_results = base.read(PUBLIC / "west_rd_exponent_agreement/results.json")
    lock = output / "lock.json"
    shared.write(lock, dict(common_threshold=cut, strict_threshold=strict, widths=WIDTHS,
                            protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                            historical_reference_read_before_lock=False, formal_confirmation_scored=False))
    print("Inherited July threshold and opportunity envelopes committed.", flush=True)
    by_date, frames, scored = {}, {}, {}
    for day in local.LATE:
        _, bank, scores, ready = base.detector_inputs(r, local, data, project, day, "full", None, core,
                                                      ordinary, inherited["width"], local_width)
        np.testing.assert_array_equal(bank.calls, r.engine.original(data, day, "full"))
        waveform = shared.read_observations(r, project, data, day, bank.calls)
        physical, count = prior.exchanged(waveform, bank.calls[:, 0], ready)
        support = np.isfinite(physical).all(axis=1)
        expected = ordinary_results["coverage"][f"{day}_full"]
        assert count["with_matched_donor"] == expected["with_matched_donor"]
        assert count["raw_short_waveform"] == expected["raw_short_waveform"]
        graph, _, _ = cfar.attach(r, data, project, day, "full", (bank.calls, bank.calls, None), False)
        by_date[day], frames[day] = frame_report(graph, scores, support, np.isfinite(waveform).all(axis=1),
                                                 ready, cut)
        scored[day] = graph.mark(scores)
        print(day, by_date[day], flush=True)
    a, n = r.engine.SCOPES["full"]
    ranked = r.engine.rank_inputs(scored)
    high = r.engine.earlier_score.snapshot(ranked, cut, n, a)
    tight = r.engine.earlier_score.snapshot(ranked, strict, n, a)
    assert (high["tp"], high["fp"], tight["tp"], tight["fp"]) == (136, 538, 28, 46)
    rank_bound = {}
    for width in WIDTHS:
        rank_bound[str(width)] = {
            "count_explicit_nonship_and_unassociated": any_threshold(frames, width, 3, ("explicit_nonship", "unmatched")),
            "count_only_explicit_nonships": any_threshold(frames, width, 3, ("explicit_nonship",))}
    shared.write(output / "results.json", dict(
        by_date=by_date, old_high_point=high, old_strict_point=tight, late_area_km2=a,
        single_threshold_envelopes=rank_bound, oracle_posthoc_not_a_detector=True,
        lock_sha256=sha256(lock.read_bytes()).hexdigest(), formal_confirmation_scored=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Preserve the original opportunity audit.")
    with TemporaryDirectory(prefix="west_opportunity_", dir=HERE) as scratch:
        output = Path(scratch)
        with patch.multiple(shared, NEW_FEATURES=prior.FEATURES, measure=prior.measurement):
            run(args.project, args.data, output)
        if args.verify:
            hashes = {}
            for name in FILES:
                payload = (output / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Reference and support replay differs in {name}.")
                hashes[name] = sha256(payload).hexdigest()
            shared.write(HERE / "verification.json", dict(byte_exact=hashes, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)


if __name__ == "__main__":
    main()
