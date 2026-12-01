"""Independently enumerate chart components and convolve their costs with integer arithmetic."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import networkx as nx
from networkx.algorithms.bipartite.matching import maximum_matching
import numpy as np

from bounds import HERE, EXPLICIT, UNKNOWN, SHIP, load


def enum_scene(scene):
    connected = nx.Graph()
    for i, refs in enumerate(scene.neighbors):
        if refs:
            connected.add_edges_from([(("chart", int(scene.owner[i])), ("ship", ref)) for ref in refs])
    cases = []
    components = list(nx.connected_components(connected))
    tally = Counter(components=len(components))
    for nodes in components:
        charts = sorted(v for tag,v in nodes if tag == "chart")
        options = []
        for chart in charts:
            idx = np.flatnonzero(scene.owner == chart)
            touch = idx[scene.kind[idx] == SHIP]
            cuts = np.unique(scene.score[touch])
            # Every possible prefix can stop immediately after its lowest ship-touching
            # tie. Descent past that tie only adds nonnegative costs, with no more ships.
            options.append([np.inf]+list(cuts))
        tally["max_charts_in_component"] = max(tally["max_charts_in_component"],len(charts))
        states = set()
        for choice in product(*options):
            tally["evaluated_component_settings"] += 1
            accepted = []
            for chart, cut in zip(charts,choice):
                ii = np.flatnonzero((scene.owner == chart) & (scene.score >= cut))
                accepted.extend((float(scene.score[i]-cut),int(i)) for i in ii)
            accepted.sort(key=lambda v:(-v[0],v[1]))
            relations = nx.Graph()
            left = []
            named, unknown, greedy = 0, 0, set()
            for _,i in accepted:
                named += int(scene.kind[i] == EXPLICIT)
                unknown += int(scene.kind[i] == UNKNOWN)
                if scene.neighbors[i]:
                    left.append(("report",i))
                    relations.add_edges_from([(("report",i),("ref",r)) for r in scene.neighbors[i]])
                    hit = next((r for r in scene.neighbors[i] if r not in greedy), None)
                    if hit is not None:
                        greedy.add(hit)
            best = len(maximum_matching(relations,top_nodes=left))//2 if left else 0
            states.add((best,len(greedy),named,unknown,len(left)))
        cases.append(states)
    return cases, dict(tally)


def frontier(cases, match):
    # For each attainable hit count retain the smallest all/explicit costs as two
    # separate lexicographic objectives, storing the other cost as a tie-breaker.
    front = [{0:(0,0)},{0:(0,0)}]
    for cases_here in cases:
        changed = [defaultdict(lambda:(float("inf"),float("inf"))) for _ in range(2)]
        for best,greedy,named,unknown,touch in cases_here:
            hits = best if match=="optimal" else greedy
            total = named+unknown+touch-hits
            for j, pair in enumerate(((total,named),(named,total))):
                for before,(a,b) in front[j].items():
                    newhits = before+hits
                    changed[j][newhits] = min(changed[j][newhits],(a+pair[0],b+pair[1]))
        front = changed
    return front


def summarize(front, target, budget):
    result = {}
    for mapping,name in zip(front,("all_extras","explicit_only")):
        objective, secondary, hits = min((a,b,h) for h,(a,b) in mapping.items() if h>=target)
        ratio, precision_hits, precision_cost = max((Fraction(h,h+a),h,a) for h,(a,_) in mapping.items() if h>=target)
        result[name] = dict(minimum_for_at_least_target=objective,
                            other_cost_at_same_optimum=secondary,
                            hits_at_lexicographic_optimum=hits,
                            exact_target_primary_then_secondary=mapping.get(target),
                            max_hits_at_density_budget=max(h for h,(a,_) in mapping.items() if a<=budget),
                            best_precision_at_target_or_higher=dict(precision=float(ratio),hits=precision_hits,
                                                                  extras_under_this_cost=precision_cost))
    return result


def main(project,data):
    scopes, _ = load(project,data)
    original = json.loads((HERE/"results.json").read_bytes())
    result = {}
    for key,scenes in scopes.items():
        old = original[key]
        cases, by_day = [], {}
        for scene in scenes:
            alternatives, meta = enum_scene(scene)
            cases.extend(alternatives)
            by_day[scene.day] = meta
        bounds = {}
        for name in ("optimal","greedy"):
            bounds[name] = summarize(frontier(cases,name), old["target"], old["extras_budget"])
            for obj in ("all_extras","explicit_only"):
                assert bounds[name][obj]["minimum_for_at_least_target"]==old[obj]["proven_lower"]
        result[key] = dict(component_enumeration=by_day, independent_integer_bounds=bounds)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    a = p.parse_args()
    main(a.project,a.data)
