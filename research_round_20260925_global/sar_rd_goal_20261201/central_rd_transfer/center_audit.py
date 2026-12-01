"""Verify whether the unique benchmark reference lies within the registered 160 m crop."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

from study import ARMS, HERE, fit, load_model, view
sys.path.insert(0, str(fit.ROOT / "gfw_candidate_transfer"))
import target


def inclusion(truth, lonlat, y):
    xyz = np.asarray([r[1] for r in truth])
    roles = [r[0] for r in truth]
    lon, lat = lonlat.T
    points = target.xyz(lat, lon)
    neigh = cKDTree(xyz).query_ball_point(points, 200.)
    assert all(len(v) == 1 for v in neigh)
    idx = np.array([v[0] for v in neigh])
    assert len(np.unique(idx)) == len(idx)
    assert all(roles[i] == ("ship" if label else "nonship") for i,label in zip(idx,y))
    lon, lat = np.radians(lon), np.radians(lat)
    e = np.column_stack((-np.sin(lon), np.cos(lon), 0*lon))
    n = np.column_stack((-np.cos(lon)*np.sin(lat), -np.sin(lon)*np.sin(lat), np.cos(lat)))
    delta = xyz[idx] - points
    en = np.stack([np.sum(delta*v, axis=1) for v in (e,n)], axis=1)
    return np.max(np.abs(en), axis=1) <= 80.


def run(data):
    torch.set_num_threads(2)
    refs = target.early()
    refs.update({day:target.held(day) for day in fit.CHECK[-2:]})
    counts, records = {}, {}
    for day,(truth,_) in refs.items():
        obs = fit.windows(day)
        y = obs["y"]
        with np.load(data/"paired_embedding_geography"/(day+".npz")) as z:
            assert np.array_equal(z["y"], y)
            inside = inclusion(truth,z["lonlat"],y)
        counts[day] = {lab:{"all":int(np.sum(y==v)),"center_inside":int(np.sum((y==v)&inside))}
                       for lab,v in (("ship",1),("nonship",0))}
        if day not in fit.CHECK[-2:]:
            continue
        records[day] = {}
        for arm in ("paired", *ARMS):
            p = np.mean([fit.encode(load_model(data,arm,s),view(obs["rd"],arm))[0] for s in fit.SEEDS],axis=0)
            records[day][arm] = {}
            for tag, mask in (("inside",inside),("outside",~inside)):
                n_pos, n_neg = int(y[mask].sum()), int(np.sum((y==0)&mask))
                result = fit.assess(y[mask],p[mask]) if min(n_pos,n_neg)>0 else {"ships":n_pos,"nonships":n_neg,"auc":None,"ap":None}
                records[day][arm][tag] = result
    fit.save(HERE / "center_audit.json", dict(dates=counts,later=records,
             checks="unique reference within the same 200 m ball, same role and candidate array order"))
    

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    run(p.parse_args().data)
