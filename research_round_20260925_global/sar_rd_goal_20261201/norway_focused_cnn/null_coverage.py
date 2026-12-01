"""Measure how often locked search outputs would cover uniformly drawn, equally observable sea positions."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.affinity import translate
from shapely.ops import transform
from pyproj import Transformer

from assess import admitted
from extended_reference import fetch
from scan import HERE, GROUPS, MODES, SETTINGS, read, write
from time_brackets import info


def draws_for_track(positions, domains, rng, draws):
    first = sorted(positions)[0]
    origin = positions[first]
    feasible = domains[first]
    for group, position in positions.items():
        if group != first:
            offset = origin-position
            feasible = feasible.intersection(translate(domains[group], xoff=offset[0], yoff=offset[1]))
    assert feasible.is_valid and feasible.area > 0
    shapely.prepare(feasible)
    xmin, ymin, xmax, ymax = feasible.bounds
    samples = []
    used = 0
    while used < draws:
        n = max(1024, 4*(draws-used))
        x = rng.uniform(xmin, xmax, n)
        y = rng.uniform(ymin, ymax, n)
        mask = shapely.contains_xy(feasible, x, y)
        accepted = np.stack((x[mask], y[mask]), axis=1)[:draws-used]
        samples.append(accepted)
        used += len(accepted)
    samples = np.concatenate(samples)
    return {g:samples+(p-origin) for g,p in positions.items()}


def run(project, data, scope):
    cache = data / HERE.name
    domains = {g:shapely.from_wkb((cache / f"domain_{g}.wkb").read_bytes()) for g in GROUPS}
    if scope == "full":
        references, domains, _ = fetch(project, data)
    else:
        references, _, _ = admitted(project, data, domains)
        water = info(project,data)[2]
        to_grid = Transformer.from_crs(4326,3035,always_xy=True).transform
        mask = transform(to_grid,shapely.segmentize(water,.002))
        domains = {g:domain.intersection(mask) for g,domain in domains.items()}
    rng = np.random.default_rng(20261202)
    draws = 20000
    controls = [draws_for_track(references[k], domains, rng, draws) for k in sorted(references)]
    with np.load(cache / "blind.npz") as stored:
        rows = stored["rows"]
    reports = {f"{a}/{s}":rows[(rows[:,0]==ai)&(rows[:,1]==si)][:,[2,4,5]]
               for ai,a in enumerate(MODES) for si,s in enumerate(SETTINGS)}
    classical = data / "norway_rd_search/private/blind_positions.npz"
    with np.load(classical) as z:
        reports.update({"classical/"+k:z[k] for k in z.files})
    results = {}
    for name, candidate in reports.items():
        trees = {g:cKDTree(candidate[candidate[:,0]==g, 1:]) for g in GROUPS}
        nearest = [[trees[g].query(query, k=1)[0] for g,query in locations.items()] for locations in controls]
        table = {}
        for radius in (120,200,240):
            covered = np.stack([np.minimum.reduce(distances)<=radius for distances in nearest])
            counts = np.sum(covered, axis=0)
            table[str(radius)] = dict(mean_uniform_references_covered=float(counts.mean()),
                        fraction_all_uniform_references_covered=float(np.mean(counts==len(controls))),
                        counts_0_to_n=np.bincount(counts,minlength=len(controls)+1).tolist())
        results[name] = dict(alarms=len(candidate), coverage_by_radius_m=table)
    write(HERE / ("spatial_null_"+scope+".json"), dict(draws_per_reference=draws, seed=20261202,
          reference_scope=scope,
          eligible_tracks=len(controls), admissible_burst_multiplicities=sorted(map(len,controls)),
          respects_each_tracks_group_intersection=True, uniform_reference_is_a_geometric_control=True,
          uniform_independent_draws_for_each_track=True, distinct_alarm_matching=False,
          methods=results))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("scope",choices=("full","parent"))
    a=p.parse_args()
    run(a.project,a.data,a.scope)
