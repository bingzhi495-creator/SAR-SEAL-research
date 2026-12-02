"""Rescore the existing staggered CNN candidate bank by local phase agreement."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely import covers, from_wkb, points, prepare
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "october_staggered_cnn"))
import experiment as prior

ex = prior.ex
WORK = ex.DATA / HERE.name
BUDGETS = {"low": 56, "medium": 280}
VOTES = ("original", "mean", "second_highest")


def nearest_phase_readout(fine_score, indices):
    """Read valid immediate fine-grid neighbours from one parity only."""
    valid = np.isfinite(fine_score)
    kernel = np.ones((3, 3), dtype=np.float64)
    value = ndimage.convolve(np.where(valid, fine_score, 0), kernel, mode="constant")
    count = ndimage.convolve(valid.astype("i2"), kernel.astype("i2"), mode="constant")
    n = count[indices]
    result = np.divide(value[indices], n, out=np.full(len(n), np.nan), where=n > 0)
    return result, n


def direct_neighbor_check(field, r, c):
    values = field[max(r-1,0):r+2, max(c-1,0):c+2]
    finite = values[np.isfinite(values)]
    return (np.mean(finite) if len(finite) else np.nan), len(finite)


def views_in_part(group, pi, part, folder, geom, relative, score, model):
    suffix = part["suffix"]
    with np.load(folder / str(group) / f"sea_{suffix}.npz") as old:
        previous_power, mask, previous_xy = old["power"], old["mask"], old["xy"]
    path = ex.DATA / "october_subcell_sampling" / str(group) / f"means_{suffix}.npz"
    with np.load(path, allow_pickle=False) as arr:
        power, valid, eligible, xy = (arr[k] for k in ("power", "valid", "eligible", "xy"))
    np.testing.assert_array_equal(power[::2, ::2][mask], previous_power[mask])
    np.testing.assert_array_equal(xy[::2, ::2][mask], previous_xy)
    maps, rows = [], []
    for j, phase in enumerate(prior.PHASES):
        row, col = map(int, phase)
        p, v, possible, coords = (a[row::2, col::2] for a in (power, valid, eligible, xy))
        core = prior.center_mask(v, possible)
        r, c = np.nonzero(core)
        core[r, c] = covers(geom, points(coords[r, c]))
        if phase == "00":
            assert int(core.sum()) == part["searched_cells"]
        field = prior.surface(p, core, relative, score, model)
        dense = np.full(power.shape, -np.inf)
        dense[row::2, col::2] = field
        maps.append(dense)
        peak = core & (field == ndimage.maximum_filter(field, 3, mode="constant", cval=-np.inf))
        for r, c in zip(*np.nonzero(peak)):
            rows.append((2*r+row, 2*c+col, *coords[r,c], field[r,c], j))
    return maps, rows


def freeze():
    WORK.mkdir(exist_ok=True, parents=True)
    previous_lock = ex.read(prior.HERE / "blind.json")
    previous_rows = prior.CACHE / "ranked.npz"
    assert ex.sha(previous_rows) == previous_lock["sha256"] and not previous_lock["uses_broadcast"]
    with np.load(previous_rows, allow_pickle=False) as z:
        original = z["union"]
    link = {(int(g), x, y):i for i,(g,x,y,_) in enumerate(original)}
    assert len(link) == len(original) == 49696
    model,relative,score,_,_,_,_ = prior.bind(ex.PROJECT)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    nets, registration = prior.checkpoints(ex.PROJECT, model)
    assert json.loads(json.dumps(registration)) == ex.read(ex.PROJECT/"october_model_transfer/registration.json")
    meta, folder = ex.domain(prior.DAY)
    votes = np.full((len(original), len(prior.PHASES)), np.nan)
    seen = np.zeros(len(original), dtype=bool)
    audit_checks, maxima = 0, 0.
    coverage = Counter()
    for g, group in zip(meta["groups"], meta["parts"]):
        geom = from_wkb((folder/f"domain_{g}.wkb").read_bytes())
        prepare(geom)
        for pi, part in enumerate(group["parts"]):
            maps, rows = views_in_part(g, pi, part, folder, geom, relative, score, nets["sea_background"])
            kept = [(link[g,x,y], r, c, s, arm) for r,c,x,y,s,arm in rows if (g,x,y) in link]
            for index, r, c, value, own in kept:
                assert not seen[index] and value == original[index,3]
                seen[index] = True
            index, r, c, own = np.array([(i,r,c,j) for i,r,c,_,j in kept], dtype=int).T
            for j, field in enumerate(maps):
                values, n = nearest_phase_readout(field, (r,c))
                votes[index,j] = values
                same = own == j
                assert np.array_equal(values[same], original[index[same],3]) and np.all(n[same]==1)
                for m in np.unique(np.linspace(0,len(index)-1,min(len(index),8),dtype=int)):
                    direct, count = direct_neighbor_check(field,r[m],c[m])
                    assert count == n[m]
                    audit_checks += 1
                    if count:
                        maxima = max(maxima,float(abs(direct-values[m])))
    assert seen.all() and maxima < 1e-12
    agreement = np.isfinite(votes).all(1)
    coverage.update(np.isfinite(votes).sum(1).tolist())
    method_scores = {"original": original[:,3].copy()}
    mv = method_scores["original"].copy()
    mv[agreement] = votes[agreement].mean(axis=1)
    method_scores["mean"] = mv
    second = method_scores["original"].copy()
    second[agreement] = np.partition(votes[agreement], 2,axis=1)[:,2]
    method_scores["second_highest"] = second
    outputs = {}
    for scope, eligible in (("all", np.ones(len(agreement),bool)), ("complete",agreement)):
        indices = np.flatnonzero(eligible)
        for name,new_score in method_scores.items():
            assert np.array_equal(new_score[~agreement], original[~agreement,3])
            order = indices[np.argsort(-new_score[indices], kind="stable")]
            outputs[f"{scope}__{name}"] = np.column_stack((original[order,:3],new_score[order]))
    np.testing.assert_array_equal(outputs["all__original"],original)
    existing = outputs["all__original"]
    path = WORK / "ranked.npz"
    np.savez_compressed(path, **outputs)
    ex.save(HERE/"blind.json",dict(used_reference=False, sha256=ex.sha(path),
             broad_area_km2=meta["combined_exposure_km2"], candidates=len(existing),
             numbers_of_valid_voters=dict(sorted(coverage.items())), per_phase_direct_checks=audit_checks,
             direct_neighbor_max_probability_error=maxima, all_original_probabilities_exact=True,
             budgets=BUDGETS, fixed_source_threshold=prior.SOURCE_THRESHOLD))


def evaluate():
    reg = ex.read(HERE / "blind.json")
    path = WORK / "ranked.npz"
    assert ex.sha(path) == reg["sha256"] and not reg["used_reference"]
    refs = ex.ordinary_references(prior.DAY)
    baseline = ex.read(prior.HERE/"results.json")["models"]["union"]
    assert len(refs) == 14
    results, matched, positions = {}, {}, {}
    with np.load(path,allow_pickle=False) as z:
        for arm in z.files:
            arr = z[arm]
            graph, _ = prior.matching_graph(arr[:,:3],refs)
            cuts = {**BUDGETS,"source_threshold":int((arr[:,3]>=prior.SOURCE_THRESHOLD).sum()),"full":len(arr)}
            group = {}
            matched[arm], positions[arm] = {}, {}
            for kind,n in cuts.items():
                small = {k:d for k,d in graph.items() if k[1]<n}
                assigned = {str(g):prior.assign(arr[:n,:3],small,len(refs),g,False) for g in ex.GATES}
                rec = {g:entry[0] for g,entry in assigned.items()}
                group[kind] = dict(alarms=n,by_radius_m=rec)
                matched[arm][kind] = {g:entry[1] for g,entry in assigned.items()}
                positions[arm][kind] = set(map(tuple, arr[:n,:3]))
                if arm=="all__original":
                    assert rec==baseline[kind]["by_radius_m"] and n==baseline[kind]["alarms"]
            results[arm] = group
    agreement = {}
    for arm in ("all__mean","all__second_highest"):
        agreement[arm] = {}
        for kind in (*BUDGETS,"source_threshold"):
            prior_pos, new_pos = positions["all__original"][kind],positions[arm][kind]
            orig = matched["all__original"][kind]["200"]
            new = matched[arm][kind]["200"]
            agreement[arm][kind] = dict(shared_positions=len(prior_pos&new_pos),
                                       shared_associated_references_200m=len(orig&new),
                                       prior_only_associated_references_200m=len(orig-new),
                                       new_only_associated_references_200m=len(new-orig))
    ex.save(HERE/"results.json",dict(references=len(refs), blind_sha256=ex.sha(HERE/"blind.json"),
            area_km2=reg["broad_area_km2"],models=results, overlap=agreement,scores_only=True,
            true_complete_ocean_precision=None,true_false_alarm_density=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","evaluate"))
    args = parser.parse_args()
    (freeze if args.stage=="freeze" else evaluate)()
