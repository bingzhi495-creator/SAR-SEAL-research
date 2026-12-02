"""Compare real same-pass focus at distinct fixed RD objects with near-identical RD scores."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "range_band_randomized_control"))
import audit

OFFSETS = {"center": (0, 0), "north": (-30, 0), "south": (30, 0),
           "west": (0, -30), "east": (0, 30)}
WINDOW_RADIUS = 8
RING_RADIUS = 5
NEAR_FOCUS = 200.


def bank(data, folder, filename):
    return np.load(audit.ordinary(data / folder / filename), allow_pickle=False)


def exclusive(calls, events, origin):
    world = audit.inverse_utm(audit.points(calls, origin))
    near = cKDTree(np.array([p for _, p in events])).query_ball_point(world, 200.)
    used = {}
    for row, matches in enumerate(near):
        if len(matches) == 1 and events[matches[0]][0] in ("ship", "nonship"):
            used.setdefault(matches[0], row)
    rows = np.array(list(used.values()), int)
    return rows, np.array([events[i][0] == "ship" for i in used], bool)


def local_values(data, day, coords):
    # Tiles cover the same 20 m grid and use a common observed-domain mask.
    source = data / "dense_later_replay" / day
    files = set(audit.read(source / "grid.json")["files"])
    blocks = {}
    out = {rule: {offset: {} for offset in OFFSETS} for rule in ("paired_grid", "sampled_ring")}
    for name, offset in OFFSETS.items():
        for i, (r, c) in enumerate(coords + offset):
            tile = f"{r // 512 * 512}_{c // 512 * 512}.npz"
            if tile in files:
                blocks.setdefault(tile, []).append((name, i, r, c))
    dy, dx = np.ogrid[-WINDOW_RADIUS:WINDOW_RADIUS + 1, -WINDOW_RADIUS:WINDOW_RADIUS + 1]
    ring = np.maximum(abs(dy), abs(dx)) >= RING_RADIUS
    sectors = [ring & row & col for row in (dy < 0, dy >= 0) for col in (dx < 0, dx >= 0)]
    for name, queries in blocks.items():
        with np.load(audit.ordinary(source / name), allow_pickle=False) as z:
            lo = z["offset"] + z["core"][:2]
            hi = lo + z["core"][2:]
            r0, c0 = z["offset"]
            valid, rd, focus = z["domain"], z["rd"], z["focused"]
        for key, i, r, c in queries:
            if not (lo[0] <= r < hi[0] and lo[1] <= c < hi[1]):
                continue
            rr, cc = r - r0, c - c0
            block = np.s_[rr - 8:rr + 9, cc - 8:cc + 9]
            mask = valid[block]
            if mask.shape != ring.shape or not mask[7:10, 7:10].all():
                continue
            chips = (rd[block], focus[block])
            if mask.all():
                out["paired_grid"][key][i] = [float(v[7:10, 7:10].max() - np.median(v[ring]))
                                              for v in chips]
            sampled = [sector & mask for sector in sectors]
            if all(cells.sum() >= 8 for cells in sampled):
                out["sampled_ring"][key][i] = [
                    float(v[7:10, 7:10].max() - np.median([np.median(v[cells]) for cells in sampled]))
                    for v in chips]
    result = {}
    for rule, offsets in out.items():
        result[rule] = {}
        for key, items in offsets.items():
            values = np.full((len(coords), 2), np.nan)
            for i, vals in items.items():
                values[i] = vals
            result[rule][key] = values
    return result


def group_pairs(score, ship, availability, width, physical=None):
    pos = np.flatnonzero(ship & availability)
    neg = np.flatnonzero(~ship & availability)
    gap = np.abs(score[pos, None] - score[None, neg])
    admitted = gap <= width
    if physical is not None:
        measured, quantities = physical
        delta = np.abs(quantities[pos, None, :] - quantities[None, neg, :])
        admitted &= (measured[pos, None] & measured[None, neg] &
                     np.all(delta <= [.3, .3, .10, .10], axis=-1))
    if not admitted.any():
        return pos[:0], neg[:0]
    penalty = (min(len(pos), len(neg)) + 1) * (1. + width)
    p, n = linear_sum_assignment(np.where(admitted, gap, penalty))
    selected = admitted[p, n]
    p, n = p[selected], n[selected]
    witness = maximum_bipartite_matching(csr_matrix(admitted), perm_type="column")
    assert len(p) == int((witness >= 0).sum())
    assert len(np.unique(p)) == len(p) and len(np.unique(n)) == len(n)
    return pos[p], neg[n]


def aligned_scores(calls, ranked):
    base = np.lexsort((calls[:, 2], calls[:, 1]))
    other = np.lexsort((ranked[:, 2], ranked[:, 1]))
    np.testing.assert_array_equal(calls[base, 1:], ranked[other, 1:])
    assert np.unique(calls[:, 1:], axis=0).shape[0] == len(calls)
    result = np.empty(len(calls))
    result[base] = ranked[other, 0]
    return result


def ranking(scores, p, n, eps=1e-7):
    valid = np.isfinite(scores[p]) & np.isfinite(scores[n])
    margin = scores[p[valid]] - scores[n[valid]]
    return dict(pairs=len(margin), ship_wins=int((margin > eps).sum()),
                nonship_wins=int((margin < -eps).sum()), ties=int((abs(margin) <= eps).sum()),
                median_margin=float(np.median(margin)) if len(margin) else None)


def focus_peak(calls, peaks, origin):
    tree = cKDTree(audit.inverse_utm(audit.points(peaks, origin)))
    matches = tree.query_ball_point(audit.inverse_utm(audit.points(calls, origin)), NEAR_FOCUS)
    floor = min(-20., float(peaks[:, 0].min()) - 1.)
    return np.array([peaks[ix, 0].max() if ix else floor for ix in matches])


def assess(data, day, scope, all_events, origin, base):
    suffix = "" if scope == "full" else "_sub"
    support_tag = "full" if scope == "full" else "sub"
    with bank(data, "paired_dense_teacher", f"{day}{suffix}_calls.npz") as z:
        calls, peaks = z["ordinary"], z["focused_teacher"]
    if scope == "full":
        np.testing.assert_array_equal(calls, base)
    assert np.all(np.diff(calls[:, 0]) <= 0.)
    rows, ship = exclusive(calls, all_events, origin)
    anchors = calls[rows]
    local = local_values(data, day, anchors[:, 1:].astype(int))
    orig = anchors[:, 0]
    scores = dict(original_rd=orig, actual_focus_peak=focus_peak(anchors, peaks, origin))
    with bank(data, "rd_score_matched_suppression", f"{day}{suffix}_calls.npz") as z:
        np.testing.assert_array_equal(calls, z["ordinary"])
        scores["rd_label_only"] = aligned_scores(calls, z["matched"])[rows]
    label_scope = "full" if scope == "full" else "external"
    with bank(data, "focused_identity_full_sea", f"{day}_vh_{label_scope}.npz") as z:
        np.testing.assert_array_equal(calls[:, 1:], z["coords"])
        np.testing.assert_array_equal(calls[:, 0], z["baseline"])
        complete = z["complete"][rows]
        for field, name in (("labelled_only", "source_true_reads_rd"), ("permuted_only", "source_permuted_reads_rd")):
            scores[name] = np.where(complete, z[field][rows], np.nan)
    with bank(data, "west_range_doppler_joint", f"{day}_features.npz") as z:
        np.testing.assert_array_equal(calls, z[f"{support_tag}_calls"])
        measured = z[f"{support_tag}_measured"][rows]
        # axis_features.ARMS[2], in order VV/VH contrast and VV/VH center fractions.
        physical = z[f"{support_tag}_features"][rows, 2]
    availability = {rule: np.isfinite(offsets["center"][:, 1]) for rule, offsets in local.items()}
    availability["peaks"] = np.ones(len(ship), bool)
    counts = {key: dict(ship=int((ship & select).sum()), nonship=int((~ship & select).sum()))
              for key, select in availability.items()}
    result = {}
    for rule, available in availability.items():
        fields = dict(scores)
        if rule != "peaks":
            fields["projected_rd_contrast"], fields["actual_focus_contrast"] = local[rule]["center"].T
        for width in (.15, .25):
            for name, constraint in (("original_score", None), ("physical_matched", (measured, physical))):
                p, n = group_pairs(orig, ship, available, width, constraint)
                trials = {}
                for direction, values in local.get(rule, {}).items():
                    if direction == "center":
                        continue
                    shifted = values[:, 1]
                    both = np.isfinite(shifted[p]) & np.isfinite(shifted[n])
                    trials[direction] = dict(center=ranking(fields["actual_focus_contrast"], p[both], n[both]),
                                             shifted=ranking(shifted, p[both], n[both]))
                result[f"{rule}_{width:.2f}_{name}"] = dict(
                    all={key: ranking(values, p, n) for key, values in fields.items()},
                    delta_original_max=float(abs(orig[p]-orig[n]).max(initial=0.)),
                    delta_original_sum=float(abs(orig[p]-orig[n]).sum()), shifts=trials)
    return dict(all_candidates=len(calls), references=dict(Counter(role for role, _ in all_events)),
                exclusive_anchors=counts, tests=result)


def run(data, project):
    results = {}
    for day in audit.DAYS:
        with bank(data, "paired_dense_teacher", f"{day}_calls.npz") as z:
            base = z["ordinary"]
        origin = audit.origin(data, day, base)
        refs = audit.references(project, data, day, origin)
        results[day] = {scope: assess(data, day, scope, ref, origin, base) for scope, ref in refs.items()}
    for day, expected in zip(audit.DAYS, ((42, 22), (123, 10)), strict=True):
        assert [s["references"]["ship"] for s in results[day].values()] == list(expected)
    return dict(formal_confirmation_scored=False, new_training=False, split="historical development replay",
                july_status="ordinary raster counts did not exactly reproduce original ambiguous-reference counts",
                one_to_one_cardinality_verified=True, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.data, args.project), indent=2, allow_nan=False)+"\n", encoding="utf8")

