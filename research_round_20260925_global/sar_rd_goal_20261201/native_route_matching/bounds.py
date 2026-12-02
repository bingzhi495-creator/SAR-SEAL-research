"""Exact reference assignment bounds for fixed public-development RD windows."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, maximum_flow
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ECHO = PUBLIC / "west_echo_only_route"
DAYS = ("20200824", "20200910")
SCOPES = ("full", "sub")
SHIFTS = (0, 2, 4, 10)


def read(path):
    return json.loads(path.read_bytes())


def edges(adjacency):
    pairs = [(i, j) for i, links in enumerate(adjacency) for j in links]
    if not pairs:
        return np.empty(0, int), np.empty(0, int)
    return np.asarray(pairs, dtype=int).T


def matching_size(adjacency, nref):
    a, b = edges(adjacency)
    graph = csr_matrix((np.ones(len(a), dtype=np.int32), (a, b)), shape=(len(adjacency), nref))
    matched = int((maximum_bipartite_matching(graph) >= 0).sum())
    if len(adjacency) * nref <= 1_000_000:
        # Independent dense assignment, with dummy columns allowing unmatched anchors.
        cost = np.zeros((len(adjacency), nref + len(adjacency)), dtype=np.int8)
        cost[a, b] = -1
        i, j = linear_sum_assignment(cost)
        assert matched == -(cost[i, j]).sum(dtype=int)
    return matched


def constrained_size(anchor_to_peak, peak_to_reference, nref):
    na, npk = len(anchor_to_peak), len(peak_to_reference)
    anchor, incoming, outgoing, reference = 1, 1 + na, 1 + na + npk, 1 + na + 2*npk
    sink = reference + nref
    ap, pi = edges(anchor_to_peak)
    po, pr = edges(peak_to_reference)
    rows = np.r_[np.zeros(na, int), anchor+ap, incoming+np.arange(npk),
                 outgoing+po, reference+np.arange(nref)]
    cols = np.r_[anchor+np.arange(na), incoming+pi, outgoing+np.arange(npk),
                 reference+pr, np.full(nref, sink)]
    graph = csr_matrix((np.ones(rows.size, np.int32), (rows, cols)), shape=(sink+1, sink+1))
    return int(maximum_flow(graph, 0, sink).flow_value)


def through(anchor_to_peak, peak_to_reference):
    return [sorted({ref for p in candidates for ref in peak_to_reference[p]})
            for candidates in anchor_to_peak]


def pair_stats(adjacency, nref):
    seen = set().union(*map(set, adjacency))
    count = matching_size(adjacency, nref)
    return dict(distinct_reference_coverage=len(seen), one_to_one_capacity=count,
                reference_losses_through_assignment_collision=len(seen)-count,
                anchors_with_no_reference=sum(not a for a in adjacency),
                anchors_eligible_for_multiple_references=sum(len(a)>1 for a in adjacency))


def halo_points(halos, shape):
    lengths = [len(h) for h in halos]
    ref_ids = np.repeat(np.arange(len(halos)), lengths)
    flat = np.concatenate([np.ravel_multi_index(h.T, shape) for h in halos])
    unique, back = np.unique(flat, return_inverse=True)
    adjacency = [[] for _ in unique]
    for j, k in zip(back, ref_ids):
        adjacency[j].append(k)
    return np.column_stack(np.unravel_index(unique, shape)), adjacency


def spatial_stats(anchors, cells, cell_refs, nref):
    tree = cKDTree(cells)
    result = {}
    for shift in SHIFTS:
        linked = tree.query_ball_point(anchors, r=shift, p=np.inf)
        stats = pair_stats(through(linked, cell_refs), nref)
        if shift == SHIFTS[-1]:
            # Enforce one output per distinct legal grid cell as well.
            stats["distinct_output_cell_capacity"] = constrained_size(linked, cell_refs, nref)
            assert stats["distinct_output_cell_capacity"] <= stats["one_to_one_capacity"]
        result[str(shift)] = stats
    return result


def focus_stats(anchors, peaks, halos, shape, nref, scorer, refs, aff, inv):
    cells, reference_links = halo_points(halos, shape)
    lookup = {tuple(point): reference_links[i] for i, point in enumerate(cells)}
    pixel = peaks[:,1:].astype(int)
    anchor_tree = cKDTree(anchors)
    links = anchor_tree.query_ball_point(pixel, r=10, p=np.inf)
    routed = np.array([bool(a) for a in links], bool)
    routed_peaks = peaks[routed]
    peak_to_refs = [lookup.get(tuple(p), []) for p in pixel[routed]]
    anchor_to_peaks = [[] for _ in anchors]
    for peak, candidates in enumerate(a for a in links if a):
        for anchor in candidates:
            anchor_to_peaks[anchor].append(peak)
    seen = set().union(*map(set, peak_to_refs))
    roles = Counter(kind for _,kind in scorer.mark(routed_peaks, refs, aff, inv))
    single = constrained_size(anchor_to_peaks, peak_to_refs, nref)
    unconstrained = matching_size(peak_to_refs, nref)
    assert single <= unconstrained <= len(seen)
    assert roles["tp"] <= unconstrained
    return dict(routed_peaks=len(routed_peaks), reference_with_eligible_peak=len(seen),
                one_peak_per_anchor_capacity=single, simultaneous_peak_capacity=unconstrained,
                actual_score_order_hits=roles["tp"],
                actual_score_order_extras=sum(roles[k] for k in ("duplicate", "explicit_nonship", "unmatched")))


def audit_day(day, scope, valid, calls, focused, source_result, lock, focus_lock, modules):
    review, prior = modules
    cat,loc,aff,inv = review.reference_positions(day)
    flags = review.bits(valid,loc)
    refs = review.reference_set(cat,flags)
    nref = sum(kind == "ship" for kind,_ in refs)
    selected = calls[calls[:,0]>=lock]
    anchors = selected[:,1:].astype(int)
    assert len(anchors) == source_result["route"]["july_center_lock"]["windows"]
    assert review.bits(valid, anchors).all()
    centers, halos = prior.spatial_support(refs,aff,inv,valid,np.zeros(2, int))
    cells, links = halo_points(halos,valid.shape)
    shifted = spatial_stats(anchors,cells,links,nref)
    center_stats = shifted["0"]
    window = shifted["10"]
    # Independently geocode the unchanged candidates under the production matcher.
    rows = Counter(kind for _,kind in prior.SCORE.mark(selected,refs,aff,inv))
    assert rows["tp"] <= center_stats["one_to_one_capacity"]
    covered = sum(bool(x) for x in cKDTree(anchors).query_ball_point(centers,r=10,p=np.inf))
    assert covered == source_result["route"]["july_center_lock"]["center_hits"]
    assert window["distinct_reference_coverage"] == source_result["route"]["july_center_lock"]["radius_upper"]
    focus = focus_stats(anchors,focused[focused[:,0]>=focus_lock],halos,valid.shape,nref,prior.SCORE,refs,aff,inv)
    raw = focus_stats(anchors,focused,halos,valid.shape,nref,prior.SCORE,refs,aff,inv)
    report = source_result["metrics"]["focus_route_july_center_lock"]["locked"]["cal_recall80"]
    assert (focus["actual_score_order_hits"],focus["actual_score_order_extras"])==(report["tp"],report["fp"])
    assert raw["routed_peaks"] == source_result["route"]["july_center_lock"]["available_paired_focus_peaks"]
    return dict(anchors=len(anchors),reference_ships=nref,
                routed_reference_centers=int(covered),actual_unmodified_anchor_hits=rows["tp"],
                actual_unmodified_anchor_extras=sum(rows[k] for k in ("duplicate","explicit_nonship","unmatched")),
                move_in_grid_cells=shifted,focused_july_lock=focus,focused_all_peaks=raw)


def run(data, project):
    sys.path.insert(0,str(ECHO))
    import review_echo as review
    prior = review.prior_route
    prior.setup(project)
    source = read(ECHO/"results.json")
    lock = source["center_route_cut"]
    focus_lock = read(PUBLIC/"paired_dense_teacher"/"thresholds.json")["locks"]["focused_teacher"]["cal_recall80"]
    result={}
    for day in DAYS:
        path=data/"west_echo_only_route"/f"{day}_echo.npz"
        with np.load(path, allow_pickle=False) as echo:
            result[day]={}
            for scope in SCOPES:
                suffix="" if scope=="full" else "_sub"
                with np.load(data/"paired_dense_teacher"/f"{day}{suffix}_calls.npz",allow_pickle=False) as saved:
                    focused=saved["focused_teacher"]
                result[day][scope]=audit_day(day,scope,echo[f"{scope}_mask"],echo[scope],focused,
                    source["by_day"][day][scope],lock,focus_lock,(review,prior))
                print(day,scope,result[day][scope],flush=True)
    out=dict(reference_match_m=200, locked_route=lock, focused_lock=focus_lock,
             upstream_summary_sha256=hashlib.sha256((ECHO/"results.json").read_bytes()).hexdigest(),
             results=result)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    a=parser.parse_args()
    run(a.data,a.project)

