"""Probe spatial connectivity with same-score known ship/nonship pairs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC/"candidate_background_control"))
import fit_and_score as prior

DAYS = ("20200719", "20200724", "20200824", "20200910")
RADII = np.max(np.abs(np.indices((5, 5)) - 2), axis=0).ravel()
CENTER = 12
TOP = (2, 4, 6)
LIMIT = .20
MASK_GAP = 2
N_PERM = 12


def connections(patches, visible):
    values = patches.reshape(-1, 2, 25)
    supported = visible.copy()
    supported[:, CENTER] = False
    ranking = np.argsort(-np.where(supported[:, None], values, -np.inf), axis=2, kind="stable")
    assert np.all(supported.sum(axis=1) >= max(TOP))
    got = []
    for top in TOP:
        allowed = np.zeros_like(values, dtype=bool)
        np.put_along_axis(allowed, ranking[:, :, :top], True, axis=2)
        allowed[:, :, CENTER] = True
        mask = allowed.reshape(-1, 2, 5, 5)
        reached = np.zeros_like(mask)
        reached[:, :, 2, 2] = True
        for _ in range(top):
            neighbors = reached.copy()
            neighbors[:, :, 1:, :] |= reached[:, :, :-1, :]
            neighbors[:, :, :-1, :] |= reached[:, :, 1:, :]
            neighbors[:, :, :, 1:] |= reached[:, :, :, :-1]
            neighbors[:, :, :, :-1] |= reached[:, :, :, 1:]
            reached = neighbors & mask
        got.append((reached.sum(axis=(-1, -2)) - 1) / top)
    return np.mean(got, axis=0)


def ring_shuffle(patches, visible, rng):
    moved = patches.copy()
    for i, observed in enumerate(visible):
        for r in (1, 2):
            cells = np.flatnonzero(observed & (RADII == r))
            moved[i][:, cells] = patches[i][:, rng.permutation(cells)]
    return moved


def features(scores, patches, mask, day):
    patches = patches.reshape(-1, 2, 25).astype(float)
    mask = mask.reshape(-1, 25)
    assert np.all(mask[:, CENTER])
    n = mask.sum(axis=1)
    kept = n >= 7
    powers, valid = patches[kept], mask[kept]
    around = valid.copy()
    around[:, CENTER] = False
    med = np.ma.median(np.ma.array(powers, mask=np.broadcast_to(~around[:, None], powers.shape)),
                       axis=2).filled(0)
    brightness = powers[:, :, CENTER] - med
    base = np.column_stack((scores[kept], n[kept], brightness))
    actual = connections(powers, valid)
    rng = np.random.default_rng(np.random.SeedSequence([20261204, int(day), 352]))
    null = []
    for _ in range(N_PERM):
        moved = ring_shuffle(powers, valid, rng)
        np.testing.assert_array_equal(powers[:, :, CENTER], moved[:, :, CENTER])
        for r in (1, 2):
            region = valid & (RADII == r)
            # A common permutation must preserve the multivariate feature pairs.
            z, t = (np.where(region[:, None], q, 0.) for q in (powers, moved))
            np.testing.assert_array_equal(np.sort(z, axis=-1), np.sort(t, axis=-1))
            np.testing.assert_allclose(np.sum(z[:, 0] * z[:, 1], axis=1),
                                       np.sum(t[:, 0] * t[:, 1], axis=1), rtol=1e-13, atol=1e-9)
        null.append(connections(moved, valid))
    return kept, dict(baseline=base, actual=np.column_stack((base, actual)),
                      shuffled=np.column_stack((base, np.mean(null, axis=0))))


def pair_positions(scores, count, labels, radius):
    p = np.flatnonzero(labels)
    n = np.flatnonzero(~labels)
    if not len(p) or not len(n):
        return np.empty((0, 2), dtype=int)
    distance = np.abs(scores[p, None] - scores[None, n])
    support = np.abs(count[p, None] - count[None, n])
    feasible = (distance <= radius) & (support <= MASK_GAP)
    penalty = (len(p)+len(n)+1.0) * (radius+1.)
    inner = np.where(feasible, distance + support * 1e-10, 2*penalty)
    rows, cols = linear_sum_assignment(np.concatenate((inner, np.full((len(p),len(p)), penalty)), axis=1))
    chosen = cols < len(n)
    assert np.all(feasible[rows[chosen], cols[chosen]])
    return np.column_stack((p[rows[chosen]], n[cols[chosen]]))


def training_members(data, day, calls):
    anchors, labels, _, _ = prior.samples(day, data)
    with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz", allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank["calls"], calls)
        x = bank["features"][:, :24].astype("f8")
    by_value = {row.tobytes(): i for i,row in enumerate(x)}
    assert len(by_value)==len(x)
    keep = np.array([by_value[v.tobytes()] for v in anchors])
    return keep, labels


def development_members(data, day, calls, scope, cutoff):
    evaluator = prior.evaluate_heads
    regions,aff,inv = evaluator.reference_sets(day,data)
    events,_ = regions[scope]
    marks = evaluator.mark(calls,events,aff,inv)
    np.testing.assert_array_equal([s for s,_ in marks], calls[:,0])
    kind = np.array([tag for _,tag in marks])
    available = (calls[:,0] >= cutoff) & np.isin(kind,("tp","explicit_nonship"))
    candidates = np.flatnonzero(available)
    if not len(candidates):
        return np.empty(0,dtype=int), np.empty(0,dtype=bool)
    xyz = np.stack([where for _,where,_ in prior.xyz(calls[candidates],inv,aff)])
    tree = cKDTree(np.stack([where for _,where in events]))
    groups = tree.query_ball_point(xyz,200.)
    selected = {}
    for candidate, near in zip(candidates,groups):
        if len(near) != 1:
            continue
        j = near[0]
        label = kind[candidate] == "tp"
        assert events[j][0] == ("ship" if label else "nonship")
        selected.setdefault(j, (candidate,label))
    if not selected:
        return np.empty(0,dtype=int), np.empty(0,dtype=bool)
    rows, labels = zip(*selected.values())
    return np.asarray(rows,dtype=int), np.asarray(labels,dtype=bool)


def read_date(data, day, scope, cutoff):
    prefix = {"training":"train","full_supported":"full","external_supported":"sub"}[scope] + "_"
    with np.load(data/"rd_masked_patch_rank"/f"{day}_patches.npz", allow_pickle=False) as bank:
        calls = bank[prefix+"calls"]
        if scope=="training":
            rows,labels = training_members(data,day,calls)
        else:
            rows,labels = development_members(data,day,calls,scope,cutoff)
        patch,mask = (bank[prefix+s][rows] for s in ("patches","mask"))
        score = calls[rows,0]
    kept, view = features(score, patch, mask, day)
    return labels[kept], score[kept], mask[kept].sum(axis=(1,2)), view, dict(
        after_identity=int(len(labels)), admitted=int(kept.sum()))


def fit(record):
    difference = {}
    diagnostics = {}
    for day,(roles,score,count,views,detail) in record.items():
        pair = pair_positions(score,count,roles,LIMIT)
        diagnostics[day] = dict(**detail,ship=int(roles.sum()),nonship=int((~roles).sum()),pairs=len(pair))
        for arm,v in views.items():
            difference.setdefault(arm,[]).append(v[pair[:,0]] - v[pair[:,1]])
    model = {}
    for arm,by_day in difference.items():
        d = np.concatenate(by_day)
        assert len(d)>0
        scale = np.maximum(np.sqrt(np.mean(np.square(d),axis=0)), 1e-3)
        x = d / scale
        fit = LogisticRegression(C=.25,fit_intercept=False,max_iter=1000,tol=1e-10)
        fit.fit(np.concatenate((x,-x)), np.repeat([True,False],len(x)))
        model[arm] = fit.coef_[0] / scale
    return model,diagnostics


def rate(delta):
    if not len(delta):
        return dict(wins=0,losses=0,ties=0,half_tie_rate=None, paired_difference_median=None)
    win = int((delta>1e-12).sum())
    lose = int((delta< -1e-12).sum())
    tie = len(delta)-win-lose
    return dict(wins=win,losses=lose,ties=tie,half_tie_rate=(win+.5*tie)/len(delta),
                paired_difference_median=float(np.median(delta)))


def evaluate(v,model,radius):
    roles,score,count,features_,detail = v
    pairs = pair_positions(score,count,roles,radius)
    p,n = pairs.T
    gaps = np.abs(score[p]-score[n])
    values = {}
    raw = {}
    for arm,coef in model.items():
        d = features_[arm][p] - features_[arm][n]
        values[arm] = rate(d@coef)
        if arm in ("actual","shuffled"):
            raw[arm] = [rate(d[:,k]) for k in (-2,-1)]
    return dict(**detail,ship=int(roles.sum()),nonship=int((~roles).sum()),pairs=len(pairs),
                abs_score_gap_median=float(np.median(gaps)) if len(gaps) else None,
                abs_score_gap_max=float(gaps.max()) if len(gaps) else None,
                abs_support_gap_median=float(np.median(np.abs(count[p]-count[n]))) if len(gaps) else None,
                raw_original_score=rate(score[p]-score[n]),models=values,raw_connectivity=raw)


def run(data):
    lock = PUBLIC/"dense_polar_channels"/"thresholds.json"
    fixed = lock.read_bytes()
    cutoff = json.loads(fixed)["locks"]["aligned"]["cal_recall80"]
    prior.evaluate_heads.scan.geolibs()
    fitted,training = fit({day:read_date(data,day,"training",cutoff) for day in DAYS[:2]})
    print("Training matched", {k:v["pairs"] for k,v in training.items()}, flush=True)
    scopes = {}
    for scope in ("full_supported","external_supported"):
        days = {}
        for day in DAYS[2:]:
            local = read_date(data,day,scope,cutoff)
            days[day] = dict(primary=evaluate(local,fitted,LIMIT),tight=evaluate(local,fitted,.10))
            print(scope,day,days[day]["primary"]["pairs"],days[day]["primary"]["models"], flush=True)
        scopes[scope] = days
    assert lock.read_bytes()==fixed
    result = dict(frozen_threshold=cutoff,threshold_sha256=hashlib.sha256(fixed).hexdigest(),
                  training=training, held_out=scopes, input_feature_names=["score","support","contrast0","contrast1"],
                  top_k=list(TOP), paired_max_abs_original_logit_gap=LIMIT, paired_max_cell_count_gap=MASK_GAP,
                  controls_per_patch=N_PERM, training_l2_C=.25, formal_confirmation="unscored",
                  newly_written_candidate_caches=0)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)


