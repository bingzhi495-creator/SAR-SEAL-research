"""Compare normalized coherent fractions at the same public Newark RD points."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("23", "28")
LENGTHS = (64, 256)
SHIFTS = ((-6, 0), (6, 0), (0, -6), (0, 6))
STEPS = (5, 10, 20)


def previous():
    spec = importlib.util.spec_from_file_location("open_newark_probe", PUBLIC/"echo_local_grid_probe/probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fractions(values, pulses):
    result = values[:, :2] / values[:, 2, None] / (pulses - 2)
    assert np.all((result >= 0) & (result <= 1. + 1e-12))
    return np.minimum(result, 1.)


def metrics(values, pulses, index):
    measured = values[index]
    norm = fractions(measured, pulses)
    magnitudes = 10*np.log10(measured)
    levels = 10*np.log10(norm)
    low = np.median(levels[1:], axis=0)
    return {
        "phase_power_contrast": float(magnitudes[0, 0] - np.median(magnitudes[1:, 0])),
        "reverse_power_contrast": float(magnitudes[0, 1] - np.median(magnitudes[1:, 1])),
        "incoherent_power_contrast": float(magnitudes[0, 2] - np.median(magnitudes[1:, 2])),
        "phase_fraction_db": float(levels[0, 0]),
        "reverse_fraction_db": float(levels[0, 1]),
        "phase_fraction_local_excess_db": float(levels[0, 0] - low[0]),
        "reverse_fraction_local_excess_db": float(levels[0, 1] - low[1]),
    }


def setup_geometry(probe, day):
    ctx, anchors, original, *_ = probe.anchor_inputs(day)
    _, arrays = probe.prior.grid_for_day(day)
    x, y, wet, core, _, _ = arrays
    points = np.column_stack((x[core], y[core]))
    indices = np.flatnonzero(core.ravel())
    tree = cKDTree(points)
    rings = tree.query_ball_tree(tree, 96. + 1e-6)
    coords = {int(index): (points[i], rings[i]) for i, index in enumerate(indices)}
    neighborhoods = {}
    for idx,(center,near) in coords.items():
        length = np.hypot(*(points[near] - center).T)
        positions = np.asarray(near)[length >= 48. - 1e-6]
        if len(positions) >= 8:
            neighborhoods[idx] = np.r_[idx, indices[positions]]
    return ctx, anchors, original, arrays, tree, indices, neighborhoods


def known_point_groups(ref, broad, arrays, tree, indices, neighborhoods):
    x, y, _, core, *_ = arrays
    gaps, closest = tree.query(ref)
    groups = []
    for gap, center in zip(gaps, indices[closest]):
        if gap > 18. or int(center) not in neighborhoods:
            continue
        r,c = np.unravel_index(center, core.shape)
        choices = [int(center)]
        for dr,dc in SHIFTS:
            i,j = r+dr,c+dc
            if not (0 <= i < core.shape[0] and 0 <= j < core.shape[1]):
                continue
            position = int(np.ravel_multi_index((i,j), core.shape))
            if position not in neighborhoods:
                continue
            if np.min(np.hypot(*(broad - [x[i,j], y[i,j]]).T)) >= 80.:
                choices.append(position)
        if len(choices)>1:
            groups.append(choices)
    return groups


def map_power(probe, day, xyz):
    pulses, meta, sign = probe.pulses(day)
    out = {}
    audit = {}
    for size in LENGTHS:
        start = (256-size)//2
        section = slice(start, start+size)
        columns = {k: v[section] for k,v in meta.items()}
        signals = probe.sample.calculate(sign, pulses[section], columns)
        powers, audit[str(size)] = probe.materialize(xyz, columns, signals, sign)
        out[size] = powers
    return out, audit


def fixed_ranks(probe, centers, strict, scores):
    result = {"original": {n:probe.score(strict,centers[:n]) for n in STEPS}}
    if not scores:
        return result
    for metric in next(iter(scores.values())):
        rank = sorted(range(len(centers)), key=lambda i: (-scores.get(i, {}).get(metric,-np.inf),i))
        result[metric] = {n:probe.score(strict,centers[rank[:n]]) for n in STEPS}
    return result


def compare_known(readings, groups):
    qualified = [[i for i in g if i in readings] for g in groups if g[0] in readings]
    qualified = [g for g in qualified if len(g)>1]
    if not qualified:
        return dict(matched_reference_centers=0, unlabelled_side_shifts=0, metrics={})
    result = {}
    for key in readings[qualified[0][0]]:
        true = np.array([readings[center][key] for center,*_ in qualified])
        controls = np.array([np.median([readings[j][key] for j in places]) for _,*places in qualified])
        result[key] = dict(median_reference_minus_shift_db=float(np.median(true-controls)),
                           positive_sites=int(np.count_nonzero(true>controls)))
    return dict(matched_reference_centers=len(qualified),unlabelled_side_shifts=sum(len(g)-1 for g in qualified),
                metrics=result)


def evaluate(probe,day):
    ctx,anchors,original,arrays,tree,indices,rings = setup_geometry(probe,day)
    ctx,_,_ = probe.route.water_domain(probe.prior,ctx)
    official = probe.prior.source_refs(ctx)
    strict = official["bracket60"]
    xy_strict = np.column_stack(probe.prior.TO.transform(*strict.T))
    broad = np.column_stack(probe.prior.TO.transform(*official["bracket120"].T))
    groups = known_point_groups(xy_strict,broad,arrays,tree,indices,rings)
    centers = sorted(({int(z) for z in original} | {z for group in groups for z in group}) & rings.keys())
    required = np.unique(np.concatenate([rings[c] for c in centers]))
    with np.load(probe.prior.BASE/ctx["search"]/"plane_cache.npz",allow_pickle=False) as source:
        points = source["xyz"].reshape(-1,3)[required]
    powers,audit = map_power(probe,day,points)
    physical = np.logical_and.reduce([np.all(np.isfinite(v)&(v>0),axis=1) for v in powers.values()])
    selected = {}
    for center in centers:
        idx = np.searchsorted(required,rings[center])
        assert np.array_equal(required[idx],rings[center])
        if physical[idx[0]] and physical[idx[1:]].sum()>=8:
            selected[center] = idx[physical[idx]]
    result = {}
    for size,values in powers.items():
        observations = {k: metrics(values,size,rows) for k,rows in selected.items()}
        scores = {i:observations[int(center)] for i,center in enumerate(original) if center in observations}
        result[str(size)] = dict(fixed_anchor_topk=fixed_ranks(probe,anchors,strict,scores),
                                reference_side_shift_controls=compare_known(observations,groups))
    return dict(reference_count=len(strict),fixed_original_anchors=len(anchors),materialized_grid_cells=len(required),
                shared_physical_support_grid_cells=int(physical.sum()),
                shared_full_feature_anchors=sum(int(x) in selected for x in original),
                reference_side_groups_before_physical_support=len(groups),values=result,physics_checks=audit)


def main():
    probe=previous()
    result={day:evaluate(probe,day) for day in DAYS}
    here = HERE/"results.json"
    here.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for day, content in result.items():
        print(day,content["shared_full_feature_anchors"],content["values"]["256"],flush=True)


if __name__=="__main__":
    main()
