"""Use area-normalized, leave-block-out score tails on sealed RD candidates."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "candidate_background_control"))
from fit_and_score import EARLY, LATER, OLD, get, evaluate_heads, put as write
import fit_and_score
sys.path.insert(0, str(PUBLIC / "within_scene_context"))
from context import masks

BLOCK = 512
CELL_AREA = .0004
PRIOR_AREA = BLOCK ** 2 * CELL_AREA
METHODS = ("ordinary", "global_tail", "local_tail", "displaced_tail")


def tail(sorted_values, query):
    return len(sorted_values) - np.searchsorted(sorted_values, query, side="left")


def group_points(calls, areas):
    points = calls[:, 1:].astype(int)
    assert np.array_equal(points, calls[:,1:])
    group = defaultdict(list)
    for i, (r,c) in enumerate((points // BLOCK) * BLOCK):
        group[int(r),int(c)].append(i)
    assert all(areas[k] > 0 for k in group)
    return {key: np.array(ids,dtype=int) for key,ids in group.items()}


def neighborhoods(areas, group, scores):
    result = {}
    for (r,c) in group:
        ring = [(r+di,c+dj) for di in (-BLOCK,0,BLOCK)
                for dj in (-BLOCK,0,BLOCK) if di or dj]
        area = sum(areas.get(k,0) for k in ring)
        arrays = [scores[group[k]] for k in ring if k in group]
        result[r,c] = area, np.sort(np.concatenate(arrays)) if arrays else np.empty(0)
    return result


def displaced(regions):
    strata = defaultdict(list)
    for key,(area,_) in regions.items():
        band = 0 if not area else 1 + np.searchsorted([25,100,300],area,side="right")
        strata[band].append(key)
    pairs = {}
    for band, keys in sorted(strata.items()):
        keys.sort()
        if not band:
            pairs.update({k:k for k in keys})
            continue
        a = np.array([regions[k][0] for k in keys])
        site = np.asarray(keys)
        separated = np.max(np.abs(site[:,None,:] - site[None,:,:]),axis=2) >= 2*BLOCK
        diff = np.abs(np.log1p(a[:,None]) - np.log1p(a[None,:]))
        cost = np.where(separated,diff,1e9)
        np.fill_diagonal(cost,100.)
        i,j = linear_sum_assignment(cost)
        assert np.all(cost[i,j] < 1e9)
        pairs.update({keys[x]:keys[y] for x,y in zip(i,j)})
    assert set(pairs)==set(pairs.values())==set(regions)
    return pairs


def feature_scores(calls, area_map):
    scores = calls[:,0]
    areas = {k: int(mask.sum())*CELL_AREA for k,mask in area_map.items()}
    assert sum(areas.values()) > 0
    group = group_points(calls,areas)
    for (r,c),idx in group.items():
        yy,xx=(calls[idx,1:].astype(int)-[r,c]).T
        assert area_map[r,c][yy,xx].all()
    total = sum(areas.values())
    global_density = (tail(np.sort(scores),scores)-.5) / total
    assert (global_density>0).all()
    regions = neighborhoods(areas,group,scores)
    shifted = displaced(regions)
    out = {"ordinary": scores, "global_tail": -np.log(global_density)}
    sample_count = 0
    for method in ("local_tail","displaced_tail"):
        pred = np.empty(len(calls))
        for key, rows in group.items():
            site = shifted[key] if method=="displaced_tail" else key
            area, reference = regions[site]
            count = tail(reference,scores[rows])
            density = (count + PRIOR_AREA * global_density[rows])/(PRIOR_AREA+area)
            pred[rows] = -np.log(density)
            if method=="local_tail":
                assert count[0] == np.count_nonzero(reference >= scores[rows[0]])
                sample_count += 1
        out[method] = pred
    assert all(np.isfinite(v).all() for v in out.values())
    direct = sum(shifted[key]!=key for key in regions)
    assert np.array_equal(np.argsort(-out["global_tail"],kind="stable"),
                          np.argsort(-scores,kind="stable"))
    report = dict(candidates=len(calls),candidate_blocks=len(regions),effective_measured_area_km2=total,
        blocks_without_neighbor_area=sum(a==0 for a,_ in regions.values()),moved_control_blocks=direct,
        affected_control_candidates=sum(len(i) for k,i in group.items() if shifted[k]!=k),
        neighbor_area_quantiles=np.quantile([a for a,_ in regions.values()],[0,.25,.5,.75,1]).tolist(),
        control_median_abs_area_disagreement_km2=float(np.median([
            abs(regions[k][0]-regions[shifted[k]][0]) for k in regions])),
        direct_counts_checked=sample_count,prior_area_km2=PRIOR_AREA)
    return out,report


def apply(day,data):
    cached = data / HERE.name
    report = {}
    meta = get(PUBLIC/"candidate_background_control"/f"scan_{day}.json")
    for scope in (("cal",) if day in EARLY else ("full","sub")):
        suffix = "_sub" if scope=="sub" else ""
        with np.load(data/OLD.name/f"{day}{suffix}_calls.npz",allow_pickle=False) as z:
            calls = z["ordinary"]
        scores,info = feature_scores(calls,masks(data,day,scope))
        expected_area = meta["isolated_area_km2" if scope=="sub" else "area_km2"]
        assert abs(info["effective_measured_area_km2"] - expected_area) < 1e-8
        ordered = {}
        for method in METHODS:
            ix = np.argsort(-scores[method],kind="stable")
            ordered[method] = np.column_stack((scores[method][ix],calls[ix,1:]))
            assert np.array_equal(ordered[method][np.argsort(ix),1:],calls[:,1:])
        assert np.array_equal(ordered["ordinary"],calls)
        np.savez_compressed(cached/f"{day}{suffix}_calls.npz",**ordered)
        report[scope]=info
    write(f"scan_{day}.json",meta)
    write(f"support_{day}.json",report)


def run(stage,data):
    (data/HERE.name).mkdir(exist_ok=True)
    fit_and_score.HERE = evaluate_heads.HERE = HERE
    if stage=="calibrate":
        for day in EARLY:
            apply(day,data)
        evaluate_heads.calibrate(data)
    else:
        path=HERE/"thresholds.json"
        seal=hashlib.sha256(path.read_bytes()).digest()
        assert get(path)["ships"]==88
        for day in LATER:
            apply(day,data)
        evaluate_heads.evaluate(data)
        assert seal==hashlib.sha256(path.read_bytes()).digest()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","evaluate"))
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    run(args.stage,args.data)
