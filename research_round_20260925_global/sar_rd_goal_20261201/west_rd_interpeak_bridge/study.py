"""Test measured inter-peak bridges at fixed West RD proposal positions."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("original", "proximity", "real_bridge", "left_shift", "right_shift")
GRID = 20.
MIN_SEPARATION = 240.
MAX_SEPARATION = 480.
RIBBON_HALF = 40.
SHAM_WIDTH = 120.
MIN_COMMON = .9
DROP = .5
POWER_MIN = 1.
RF_RADIUS = 8
MODES = ("cal_recall80", "cal_strict", "area_precision90")
FILES = ("lock.json", "results.json")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, packet):
    path.write_text(json.dumps(packet, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                    encoding="utf8", newline="\n")


def neighborhoods(calls, raw_cut):
    rc = calls[:, 1:].astype(int)
    np.testing.assert_array_equal(calls[:, 1:], rc)
    score = calls[:, 0]
    selected = np.flatnonzero(score >= raw_cut-DROP)
    positions = cKDTree(rc).query_ball_point(rc[selected], MAX_SEPARATION/GRID)
    pairs = {}
    for i, options in zip(selected, positions, strict=True):
        candidates = np.asarray(options, dtype=int)
        distance2 = np.square(rc[candidates]-rc[i]).sum(axis=1)
        known = (distance2 > (MIN_SEPARATION/GRID)**2) & (score[candidates] > score[i])
        exact = candidates[known]
        if len(exact):
            order = np.lexsort((rc[exact,1], rc[exact,0], -score[exact], distance2[known]))
            pairs[int(i)] = int(exact[order[0]])
    return rc, selected, pairs


def corridor(a, b):
    delta = b-a
    normal = np.array((-delta[1], delta[0]))
    length = np.linalg.norm(delta)
    border = ceil(RIBBON_HALF/GRID)
    low, high = np.minimum(a,b)-border, np.maximum(a,b)+border+1
    rr, cc = np.mgrid[low[0]:high[0], low[1]:high[1]]
    points = np.column_stack((rr.ravel(), cc.ravel()))
    rel = points-a
    along = rel@delta
    across = abs(rel@normal/length)
    in_band = (along >= 0.) & (along <= length**2+.001) & (across <= RIBBON_HALF/GRID + 1e-10)
    cells = points[in_band]
    center = np.rint(normal*(SHAM_WIDTH/GRID/length)).astype(int)
    assert not np.all(center == 0)
    deck = cells[None] + np.array((np.zeros(2, dtype=int), center, -center))[:, None, :]
    endpoints = np.flatnonzero(np.logical_or((cells == a).all(axis=1), (cells == b).all(axis=1)))
    assert len(endpoints) == 2
    return deck, cells-low, tuple(high-low), endpoints


def connected(values, positions, shape, endpoints):
    field = np.zeros(shape, dtype=bool)
    field[tuple(positions.T)] = values
    labeled, _ = label(field)
    start, finish = labeled[tuple(positions[endpoints].T)]
    return bool(start != 0 and start == finish)


def check():
    a, b = np.array([20, 22]), np.array([20, 39])
    decks, pos, shape, ends = corridor(a,b)
    np.testing.assert_array_equal(decks[1]-decks[0], decks[0]-decks[2])
    inside = np.ones(len(pos), dtype=bool)
    assert connected(inside, pos, shape, ends)
    inside[pos[:,1] == pos[:,1].max()//2] = False
    assert not connected(inside, pos, shape, ends)
    calls = np.array([[1., 1, 31], [.9, 1, 13], [.8, 1, 18]])
    assert neighborhoods(calls, .5)[2] == {1: 0, 2: 0}


def read_tile(ordinary, root, row, col):
    path = ordinary(root/f"{row}_{col}.npz")
    with np.load(path, allow_pickle=False) as data:
        array = np.stack((data["vh"], data["vv"]))
        domain = data["domain"]
        offset = data["offset"]
        start = data["core"][:2]
    assert tuple(offset + start) == (row,col)
    assert array.dtype == np.float32 and np.isfinite(array).all()
    return array, domain, offset


@torch.inference_mode()
def measurements(r, data, day, calls, nets, raw_cut):
    positions, requested, pairs = neighborhoods(calls, raw_cut)
    groups = defaultdict(list)
    for a,b in pairs.items():
        owner = positions[a]//512*512
        groups[tuple(owner)].append((a,b))
    common = np.zeros(len(calls), bool)
    shape_readout = {arm: np.zeros(len(calls), bool) for arm in ARMS[2:]}
    geometry_fail = no_tile = 0
    main_connect = {name: 0 for name in ("support_only", "response_only", "power_only", "joint")}
    common_cells = []
    max_error, n_replayed = 0., 0
    max_candidate_gap = 0.
    comparisons = []
    for (r0,c0), rows in sorted(groups.items()):
        array, domain, offset = read_tile(r.engine.audit.ordinary, data/"dense_polar_channels"/day, r0,c0)
        patches = {}
        for a,b in rows:
            sites, pix, shape, end = corridor(positions[a]-offset, positions[b]-offset)
            good = ((sites >= 0) & (sites < domain.shape)).all(axis=2)
            if not good.all():
                no_tile += 1
                continue
            supported = domain[tuple(sites.transpose(2,0,1))].all(axis=0)
            if not supported[end].all() or supported.mean() < MIN_COMMON:
                geometry_fail += 1
                continue
            patches[a] = (b, sites, pix, shape, end, supported)
        if not patches:
            continue
        # Crop convolutions only outside the full 8-cell receptive halo.
        area = np.concatenate([site.reshape(-1, 2) for _, site, *_ in patches.values()])
        lo = np.maximum(0, area.min(axis=0)-RF_RADIUS)
        hi = np.minimum(domain.shape, area.max(axis=0)+RF_RADIUS+1)
        rs, cs = slice(lo[0],hi[0]), slice(lo[1],hi[1])
        features = torch.from_numpy(np.ascontiguousarray(array[:,rs,cs])[None])
        response = torch.stack([net(features) for net in nets]).mean(0)[0,0].numpy()
        power = array[:,rs,cs].mean(axis=0)
        for a,(b, sites, pix, shape, ends, supported) in patches.items():
            key = sites-lo
            true = positions[a]-offset-lo
            err = abs(float(response[tuple(true)]) - calls[a,0])
            max_error = max(max_error, err)
            n_replayed += 1
            if err > 2e-5:
                raise ValueError("Local calculation did not reproduce the original RD center logit")
            common[a] = True
            common_cells.append(supported.mean())
            gap = calls[b,0]-calls[a,0]
            max_candidate_gap = max(max_candidate_gap, gap)
            comparisons.append(float(np.linalg.norm(positions[b]-positions[a])*GRID))
            raw_min = calls[a,0]-DROP
            carrier_levels = power[tuple(key.transpose(2,0,1))]
            reference = carrier_levels[0, ends].min()-POWER_MIN
            robust = (carrier_levels >= reference) & supported
            center_response = response[tuple(key.transpose(2,0,1))]
            high = (center_response >= raw_min) & supported
            main_connect["support_only"] += connected(supported, pix, shape, ends)
            main_connect["response_only"] += connected(high[0], pix, shape, ends)
            main_connect["power_only"] += connected(robust[0], pix, shape, ends)
            for arm, screen in zip(ARMS[2:], high & robust, strict=True):
                shape_readout[arm][a] = connected(screen, pix, shape, ends)
            main_connect["joint"] += int(shape_readout["real_bridge"][a])
    assert n_replayed == common.sum()
    assert len(pairs) == int(common.sum()) + geometry_fail + no_tile
    assert main_connect["joint"] == int(shape_readout["real_bridge"].sum())
    edits = {"original": calls}
    eligibility = {"proximity": common, **shape_readout}
    for arm, condition in eligibility.items():
        x = calls.copy()
        x[condition,0] -= DROP
        np.testing.assert_array_equal(x[~condition], calls[~condition])
        np.testing.assert_array_equal(x[:,1:], calls[:,1:])
        edits[arm] = x
    return edits, eligibility, dict(
        original_candidates=len(calls), candidates_in_requested_score_range=len(requested),
        with_stronger_neighbor=len(pairs), in_common_support=int(common.sum()),
        disallowed_outside_ordinary_tile=no_tile, inadequate_shared_support=geometry_fail,
        original_centers_logit_revalidated=n_replayed, original_max_center_logit_error=max_error,
        common_fraction_mean=float(np.mean(common_cells)) if common_cells else None,
        actual_distance_m_summaries=(np.quantile(comparisons, [0,.25,.5,.75,1]).tolist() if comparisons else None),
        maximum_stronger_neighbor_score_difference=max_candidate_gap, diagnostic_true_connection=main_connect,
        in_common_above_original_high=int((common & (calls[:,0] >= raw_cut)).sum()),
        by_arm_trigger={arm: int(values.sum()) for arm, values in eligibility.items()})


def readable_roles(graph, ordinary_calls, arms, cut):
    high = ordinary_calls[:,0] >= cut
    actual = graph.mark(ordinary_calls[high])
    roles = np.full(len(ordinary_calls), "", dtype="<U18")
    for _, role, _, j in actual:
        roles[j] = role
    return {arm: {role: int((affected & (roles == role)).sum())
                  for role in ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")}
            for arm, affected in arms.items()}


def run(project, data, output):
    check()
    sys.path[:0] = [str(project/k) for k in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    torch.set_num_threads(2)
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    load = runpy.run_path(str(PUBLIC/"west_crowded_second_peak/deblend.py"))["models"]
    networks = load(r, project, data)
    api = r.engine.earlier_score

    def scenes(days):
        ranks = {arm: {} for arm in ARMS}
        details, impact = {}, {}
        for day in days:
            calls = r.engine.original(data, day, "full")
            updated, flags, details[day] = measurements(r, data, day, calls, networks, r.CUT)
            graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in EARLY)
            for arm, points in updated.items():
                ranks[arm][day] = graph.mark(points)
            impact[day] = readable_roles(graph, calls, flags, r.CUT)
            print(day, details[day], flush=True)
        return {arm: r.engine.rank_inputs(ranked) for arm, ranked in ranks.items()}, details, impact

    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    early, support, impact = scenes(EARLY)
    selected = {}
    for arm, rows in early.items():
        levels = api.summarize(rows, n, area)
        selected[arm] = dict(points={key: api.snapshot(rows, levels[key], n, area) for key in MODES},
                             at_original_high=api.snapshot(rows, r.CUT, n, area))
    assert selected["original"]["points"]["cal_recall80"]["threshold"] == r.CUT
    strict = selected["original"]["points"]["cal_strict"]["threshold"]
    lock = output/"lock.json"
    write(lock, dict(
        same_input_candidate_indices=True, coverage=support, native_projected_dualpolar=True,
        original_high=r.CUT, original_strict=strict, july_count_ships=n, july_area_km2=area,
        selected=selected, before_final_threshold_roles=impact, model_fitted=False,
        protocol_sha256=sha(HERE/"PROTOCOL_ZH.md"), used_late_labels_for_lock=False, formal_confirmation_scored=False))
    print("Locked July thresholds before late references.", flush=True)
    late, coverage, groups = scenes(LATE)
    area, n = r.engine.SCOPES["full"]
    assert sum(q["original_candidates"] for q in coverage.values()) == 30606
    metrics = {}
    for arm, rows in late.items():
        picked = api.summarize(rows, n, area)
        _, same = cfar.prefix_metrics(rows, ceil(.8*n))
        metrics[arm] = dict(
            original_high=api.snapshot(rows, r.CUT, n, area), original_strict=api.snapshot(rows, strict, n, area),
            july_locked={key: (api.snapshot(rows, point["threshold"], n, area) if point else None)
                         for key, point in selected[arm]["points"].items()},
            late_same132=api.snapshot(rows, same, n, area),
            late_area=api.snapshot(rows, picked["area"], n, area),
            late_area_precision90=api.snapshot(rows, picked["area_precision90"], n, area))
    b = metrics["original"]
    assert (b["original_high"]["tp"], b["original_high"]["fp"], b["late_same132"]["fp"]) == (136,631,370)
    write(output/"results.json", dict(
        evaluated_candidates=30606, reference_ships=n, actual_area_km2=area, coverage=coverage,
        at_original_high_affected_roles=groups, report=metrics, lock_sha256=sha(lock),
        formal_confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE/f).exists() for f in FILES):
        raise FileExistsError("Preserve the original West bridge evaluation.")
    with TemporaryDirectory(prefix="bridge_replay_", dir=HERE) as scratch:
        temp = Path(scratch)
        run(args.project, args.data, temp)
        if args.verify:
            receipt = {}
            for f in FILES:
                b = (temp/f).read_bytes()
                if b != (HERE/f).read_bytes():
                    raise ValueError(f"Independent bridge replay differs in {f}")
                receipt[f] = sha(HERE/f)
            write(HERE/"verification.json", dict(byte_exact=receipt, formal_confirmation_scored=False))
        else:
            for f in FILES:
                (temp/f).replace(HERE/f)
