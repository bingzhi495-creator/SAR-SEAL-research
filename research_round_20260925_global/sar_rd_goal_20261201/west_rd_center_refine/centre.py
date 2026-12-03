"""Small equivariant centre estimator for ordinary measured RD powers."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_rd_budget_integer"))
from fit_budget import EARLY, audit
from inputs import product_truth, sphere, utm

STRENGTHS = (0., .5, 1., 1.5, 2.)
HEADS = ("centroid", "ridge", "mirror", "uniform")
RIDGE = .05
SQUARE = np.column_stack(np.indices((5, 5)).reshape(2, -1)) - 2
D2 = np.square(SQUARE).sum(axis=1)
DISK = np.flatnonzero(D2 <= 4)
DISK = DISK[np.argsort(D2[DISK], kind="stable")]
OFFSETS = SQUARE[DISK]


@dataclass
class Bank:
    calls: np.ndarray
    vector: np.ndarray
    permitted: np.ndarray
    physical: np.ndarray


def directional(patches, mask):
    symmetric = (mask & mask[:, ::-1, ::-1]).reshape(-1, 25)
    power = np.exp(patches.reshape(-1, 2, 25).clip(-4., 4.))
    vectors = []
    for r2 in (2, 4):
        clean = np.where(symmetric[:, None] & (D2 <= r2), power, 0.)
        vectors.append((clean @ SQUARE) / clean.sum(axis=-1, keepdims=True))
    return np.concatenate(vectors, axis=1), symmetric[:, DISK]


def snap(predicted, allowed):
    distance = np.square(predicted[:, None] - OFFSETS).sum(axis=-1)
    distance = np.where(allowed, distance, np.inf)
    best = np.argmin(distance, axis=1)
    assert np.isfinite(distance[np.arange(len(best)), best]).all()
    return OFFSETS[best]


def read_bank(data, day, scope):
    source = audit.ordinary(data / "rd_masked_patch_rank" / f"{day}_patches.npz")
    with np.load(source, allow_pickle=False) as a:
        calls, patch, mask = (a[f"{scope}_{k}"] for k in ("calls","patches","mask"))
    assert patch.shape == (len(calls),2,5,5) and mask.shape == (len(calls),5,5)
    assert np.isfinite(patch).all() and mask.dtype == bool and mask[:,2,2].all()
    vector, permitted = directional(patch, mask)
    physical = mask.reshape(-1,25)[:, DISK]
    return Bank(calls,vector,permitted,physical)


def row_col(events, grid):
    x, y, z = events.T
    longitude = np.rad2deg(np.arctan2(y,x))
    latitude = np.rad2deg(np.arctan2(z,np.hypot(x,y)))
    xy = utm(longitude,latitude,grid.zone)
    return ((xy - grid.origin) / [20.,-20.])[:,::-1] - .5


def fit(data, project):
    x, y, mass, info, checks = [], [], [], {}, []
    for day in EARLY:
        bank = read_bank(data,day,"train")
        grid, events, label, admitted = product_truth(data,project,day)
        pos = sphere(bank.calls,grid)
        diff, neighbor = cKDTree(events).query(pos,k=2)
        ref = neighbor[:, 0]
        unique = (diff[:,0] <= 200.) & (diff[:,1] > 200.)
        eligible = unique & admitted[ref] & (label[ref] == 2)
        before = {}
        for j in np.argsort(-bank.calls[:,0],kind="stable"):
            if eligible[j]:
                before.setdefault(ref[j],j)
        rows, ids = np.array(list(before.values())), np.array(list(before))
        rc = row_col(events[ids],grid)
        assert np.max(np.linalg.norm(grid(*rc.T) - events[ids], axis=1)) < .02
        displacement = rc - bank.calls[rows,1:]
        target = snap(displacement,bank.permitted[rows])
        x.append(bank.vector[rows].transpose(0,2,1).reshape(-1,4))
        y.append(target.reshape(-1))
        mass.append(np.full(2*len(rows),1./(2*len(rows)*len(EARLY))))
        checks.append((bank,rows,displacement))
        info[day] = dict(known_training_ships=len(rows),
            ships_with_a_nonzero_supported_target=int(np.any(target!=0,axis=1).sum()),
            original_error_median_m=float(np.median(np.linalg.norm(displacement,axis=1))*20),
            best_any_permitted_error_median_m=float(np.median(np.linalg.norm(displacement-target,axis=1))*20))
    features, target, weights = np.vstack(x),np.concatenate(y),np.concatenate(mass)
    beta = np.linalg.solve(features.T @ (weights[:,None]*features)+RIDGE*np.eye(4),
                           features.T @ (weights*target))
    bias = np.mean([a.reshape(-1,2).mean(axis=0) for a in y],axis=0)
    for d,(bank,rows,truth) in zip(EARLY,checks,strict=True):
        prediction = np.einsum("nfc,f->nc",bank.vector[rows],beta)
        applied = snap(prediction,bank.permitted[rows])
        info[d]["fit_error_median_m"] = float(np.median(np.linalg.norm(truth-applied,axis=1))*20)
    digest = sha256(np.r_[beta,bias].astype("<f8").tobytes()).hexdigest()
    return (beta,bias), dict(training=info, coefficient_sha256=digest, coefficients_saved=False,
          feature_vectors=4, scope="July training only", ridge_alpha=RIDGE)


def predictions(bank, fitted, arm):
    beta, bias = fitted
    if arm == "centroid":
        return bank.vector.mean(axis=1)
    if arm == "uniform":
        return np.broadcast_to(bias,(len(bank.calls),2))
    assert arm in ("ridge","mirror")
    return np.einsum("nfc,f->nc",bank.vector,beta) * (-1. if arm == "mirror" else 1.)