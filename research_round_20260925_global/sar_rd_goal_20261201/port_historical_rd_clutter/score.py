"""Score the locked ranks against the independent historical public ship reference."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from lock import audit, HERE, PUBLIC, SEEDS, SOURCES, receipt, write

RULES = ("bracket60", "bracket120", "direct_whole_aperture")
GATES = (20, 50, 120)
ARMS = ("old_rd", "old_gec", "joint")
CASE_TO_PRIOR = {"newark_20250123": "23", "newark_20250128": "28", "savannah_20250112": "savannah"}


def get_references(data, name, area):
    if name == "newark_20250123":
        from newark23 import references
        refs, rebuilt = references(data, PUBLIC)
        assert abs(rebuilt-area) < 1e-8
        return refs
    if name == "newark_20250128":
        archive, prefix = data/"newark_subaperture28/reference.npz", ""
    else:
        archive, prefix = data/"savannah_reference_complete/anonymous_complete_searchable.npz", "scene_centre__"
    with np.load(audit.ordinary(archive), allow_pickle=False) as z:
        return {rule: z[prefix+rule] for rule in RULES}


def geodetic_distances(coordinates, refs, epsg):
    transformer = Transformer.from_crs(epsg, 4326, always_xy=True)
    pos = np.column_stack(transformer.transform(*coordinates.T))
    geod = Geod(ellps="WGS84")
    distance = np.empty((len(refs), len(pos)))
    for i, point in enumerate(refs):
        distance[i] = geod.inv(np.full(len(pos), point[0]), np.full(len(pos), point[1]), *pos.T)[-1]
    return distance


def cardinality(edges):
    if not edges.size:
        return 0
    return int((maximum_bipartite_matching(csr_matrix(edges), perm_type="column") >= 0).sum())


def summary(edges, order, values, baseline_count):
    z4 = values[order] >= 4.
    report = {str(k): {str(g): cardinality(e[:, order[:k]]) for g,e in edges.items()} for k in (5,20)}
    j = edges[120][:, order]
    least = bisect_left(range(len(order)+1), baseline_count,
                         key=lambda n:cardinality(j[:, :n])) if baseline_count else None
    return dict(at_cap=report, fixed_z4_alarms=int(z4.sum()), fixed_z4_known_matches=cardinality(j[:, z4]),
                minimum_alerts_for_old_top20_hits=least)


def identities(at_cap):
    n = cardinality(at_cap)
    mandatory = {i for i in range(at_cap.shape[0]) if cardinality(np.delete(at_cap, i, axis=0)) < n}
    # A reference with an incident edge can occupy that edge in some maximum matching.
    possible = set(np.flatnonzero(at_cap.any(axis=1)))
    return mandatory, possible


def score(data, cache):
    registered = audit.read(HERE/"lock.json")
    assert not registered["reference_inputs_opened"]
    legacy = audit.read(PUBLIC/"newark_focus_background/results.json")["days"]
    out = {}
    for case, cfg in SOURCES.items():
        artifact = cache/f"{case}.npz"
        record = registered["days"][case]
        assert receipt(artifact) == record["candidate_sha256"]
        with np.load(audit.ordinary(artifact), allow_pickle=False) as z:
            xy = z["coords"]
            orders = {key[2:]:z[key] for key in z.files if key.startswith("r_")}
            scores = {key[2:]:z[key] for key in z.files if key.startswith("s_")}
        prior = legacy[CASE_TO_PRIOR[case]]
        area = prior["area_km2"]
        refs = get_references(data, case, area)
        groups = {}
        for rule in RULES:
            ll = np.asarray(refs[rule], dtype=float).reshape(-1, 2)
            old = prior["groups"][rule]
            assert ll.shape == (old["references"],2) and np.isfinite(ll).all()
            d = geodetic_distances(xy, ll, cfg[-2])
            edges = {r: d <= r for r in GATES}
            base = cardinality(edges[120][:,:20])
            original, original_possible = identities(edges[120][:,:20])
            arms = {name: summary(edges, order, scores[name], base) for name, order in orders.items()}
            for field in ("at_cap","minimum_alerts_for_old_top20_hits"):
                assert arms["original"][field] == old["arms"]["original"][field], (case,rule,field)
            assert arms["original"]["fixed_z4_alarms"] == old["arms"]["original"]["standardized_score_z4_alerts"]
            assert arms["original"]["fixed_z4_known_matches"] == old["arms"]["original"]["z4_matches_at_120"]
            comparison = {}
            for name in ARMS:
                actual = arms[name]["at_cap"]["20"]["120"]
                null = [arms[f"sham_{name}_{s}"]["at_cap"]["20"]["120"] for s in SEEDS]
                actual_min = arms[name]["minimum_alerts_for_old_top20_hits"]
                null_min = [arms[f"sham_{name}_{s}"]["minimum_alerts_for_old_top20_hits"] for s in SEEDS]
                known, known_possible = identities(edges[120][:, orders[name][:20]])
                comparison[name] = dict(fixed_cap20_sham_hits=null,
                                        beats_sham_hit_count=sum(actual > k for k in null),
                                        ties_sham_hit_count=sum(actual == k for k in null),
                                        loses_sham_hit_count=sum(actual < k for k in null),
                                        sham_minimum_alarms_at_same_hits=null_min,
                                        beats_sham_efficiency_count=(sum(actual_min < k for k in null_min)
                                                                     if actual_min is not None else None),
                                        known_match_identities_unique=len(known)==actual and len(original)==base,
                                        guaranteed_retained=len(original&known),
                                        guaranteed_new=len(known-original_possible), guaranteed_lost=len(original-known_possible))
            groups[rule] = dict(references=len(ll), reachable_at_120=cardinality(edges[120]), arms=arms, comparison=comparison)
        out[case] = dict(area_km2=area, extra_budget=int(area//1000), groups=groups)
    return dict(results=out, lock_sha256=receipt(HERE/"lock.json"), frozen_before_reference=True,
                known_true_precision=None, true_false_alarm_density=None, formal_confirmation_scored=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"results.json")
    a=p.parse_args()
    write(a.output,score(a.data,a.cache))

