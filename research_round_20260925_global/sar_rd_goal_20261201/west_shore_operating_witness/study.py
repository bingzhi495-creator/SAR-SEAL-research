"""Restore the historical shoreline scores and audit repeat-charged acceptances."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import numpy as np

from solver import positive_closure, solve


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHORE = ROOT / "west_geographic_multiaxis_budget"
DATE = ROOT / "west_geographic_date_control"
CHARGE = ("explicit_nonship","unmatched")
TARGET, LIMIT = 132, 3
TILES = (1000,2500,5000)


def load_capture(shore, project, data, temporary):
    original = shore.load
    scenes = {}

    def collecting(name, file):
        module = original(name,file)
        if name == "recorded_mode_west":
            capture_pair = module.capture_pair

            def take(verified, source, *args):
                paired = source.paired_scores

                def observe(*rs):
                    compact = paired(*rs)
                    scenes.update({day:r[0] for day,r in compact.items()})
                    return compact

                with patch.object(source,"paired_scores",observe):
                    return capture_pair(verified,source,*args)

            module.capture_pair = take
        return module

    with patch.object(shore,"load",collecting):
        result = shore.capture(project,data,temporary)
    pair = result[2]
    if tuple(scenes)!=shore.DATES:
        raise ValueError("Expected the two published historical scene objects")
    if sum(len(s.positions) for s in scenes.values())!=len(pair["table"]):
        raise ValueError("Historical captured order does not cover the exact pool")
    return result, scenes


def map_positions(pair, scenes):
    from pyproj import Transformer

    xyz = np.vstack([s.positions for s in scenes.values()])
    lon = np.rad2deg(np.arctan2(xyz[:,1],xyz[:,0]))
    lat = np.rad2deg(np.arctan2(xyz[:,2],np.hypot(xyz[:,0],xyz[:,1])))
    to_utm = Transformer.from_crs(4326,32631,always_xy=True)
    east,north = to_utm.transform(lon,lat)
    points = np.column_stack((east,north))
    if len(points)!=len(pair["days"]) or not np.isfinite(points).all():
        raise ValueError("Invalid anonymous geographic tile indexing")
    return points


def inspect_witness(pair, scenes, shore_class, points, kept, positives, active, negatives):
    idx = kept[np.r_[positives[active],np.asarray(negatives,dtype=int)]]
    days = pair["days"][idx]
    by_day = Counter()
    for day, scene in scenes.items():
        ids = idx[days==day]
        values = np.column_stack((pair["table"][ids,0],pair["positions"][ids]))
        block = Counter(mark[1] for mark in scene.mark(values))
        by_day.update({f"{day}_{role}":n for role,n in block.items()})
    by_cart = Counter(f"{pair['days'][j]}_{pair['roles'][j]}_shore{shore_class[j]}" for j in kept[negatives])
    tiles = {}
    for width in TILES:
        keys = {(pair["days"][j],floor(points[j,0]/width),floor(points[j,1]/width)) for j in kept[negatives]}
        tiles[str(width)] = len(keys)
    return dict(original_score_greedy_by_day_role=dict(by_day),
                original_score_greedy_matching=sum(v for k,v in by_day.items() if k.endswith("_tp")),
                original_score_greedy_duplicate_count=sum(v for k,v in by_day.items() if k.endswith("_duplicate")),
                nonship_or_unmatched_by_date_role_shore=dict(by_cart),
                review_occupied_tiles_by_side_m=tiles)


def verify_old(core, previous, negatives, graph, *, scope, family):
    before = core.shared_curve(negatives,graph,LIMIT)["matched_by_shared_budget"]
    if family=="with_date":
        expected = previous["shore"]["outcomes"][scope]["gshhg_three_classes"]["shared_capacity_0_to_3"]
    else:
        expected = previous["without_date"]["outcomes"]["actual_coast_without_date"]["matched_by_shared_budget"]
    if before!=expected:
        raise ValueError(f"Historical duplicate-free curve changed: {scope}/{family}/{before}/{expected}")
    return before


def audit_scope(core, previous, pair, scenes, points, scores_full, shoreline, high, keep, scope, family):
    kept = np.flatnonzero(keep)
    scores = scores_full[kept]
    role, days = pair["roles"][kept],pair["days"][kept]
    positives = np.flatnonzero(role=="ship_neighbor")
    graph = pair["graph"][kept][positives]
    raw_high = pair["table"][kept,0]>=high
    key = [tuple(available)+(bool(h),int(coast))
           for available,h,coast in zip(np.isfinite(scores),raw_high,shoreline[kept],strict=True)]
    if family=="with_date":
        key = [k+(day,) for k,day in zip(key,days,strict=True)]
    negatives = core.forced_sets(scores,role,key,positives,CHARGE)
    prior_curve = verify_old(core,previous,negatives,graph,scope=scope,family=family)
    closure = positive_closure(scores,key,positives)

    def report(active, rejected):
        return inspect_witness(pair,scenes,shoreline,points,kept,positives,active,rejected)

    exact = solve(closure,negatives,graph,target=TARGET,limit=32,inspect=report)
    reference_offset = {}
    last = 0
    for day, scene in scenes.items():
        reference_offset[day] = last
        last += len(scene.events)
    rank = np.argsort(-pair["table"][kept[positives],0],kind="stable")
    preferences = []
    for i in kept[positives]:
        day = pair["days"][i]
        scene = scenes[day]
        row = scene.order[tuple(pair["positions"][i])]
        preferences.append([j+reference_offset[day] for j in scene.neighbors[row][0]])
    greedy_exact = solve(closure,negatives,graph,target=TARGET,limit=32,inspect=report,
                         ordered_preferences=(rank.tolist(),preferences))
    if "matched" in greedy_exact and greedy_exact["witness"]["original_score_greedy_matching"]!=greedy_exact["matched"]:
        raise ValueError("Exact fixed-order assignment disagrees with the established score routine")
    if (greedy_exact.get("certified_minimum") is not None and exact.get("certified_minimum") is not None
            and greedy_exact["certified_minimum"]<exact["certified_minimum"]):
        raise ValueError("A fixed association order cannot improve optimal assignment")
    points_at_cost = []
    for allowance, cap in enumerate(prior_curve):
        # Relaxed optimum is the exact initial upper bound.
        best = points_at_cost[-1] if points_at_cost else dict(matched=0,incumbent_cost=0)
        lo,hi = best["matched"]+1,cap
        first = True
        while lo<=hi:
            desired = hi if first else (lo+hi)//2
            first = False
            check = solve(closure,negatives,graph,target=desired,limit=allowance,inspect=report)
            if check.get("certified_infeasible"):
                hi = desired-1
            elif "matched" in check:
                best = check
                lo = check["matched"]+1
            else:
                raise ValueError(f"No independently verified feasibility verdict at {desired}/{allowance}")
        if best["matched"]!=hi:
            raise ValueError("Search failed to verify its frontier")
        points_at_cost.append(best)
    if exact.get("certified_minimum") is not None and (exact["certified_minimum"]<=LIMIT)!=(points_at_cost[-1]["matched"]>=TARGET):
        raise ValueError("Minimum certificate and capacity disagree")
    return dict(previous_duplicate_free=prior_curve,
                duplicate_charged_maximum_by_budget=[entry["matched"] for entry in points_at_cost],
                target_minimum_with_duplicates=exact, minimum_with_fixed_score_matching=greedy_exact,
                maximum_witness_at_cost_three=points_at_cost[-1],
                eligible_positive_rows=len(positives),
                positive_rows_forcing_another_ship_neighbor=sum(len(g)>1 for g in closure),
                connected_dominance_relations=sum(len(g)-1 for g in closure),
                strata=len(set(key)))


def run(project,data,working):
    from importlib.util import module_from_spec,spec_from_file_location
    specification = spec_from_file_location("published_west_shore",SHORE/"study.py")
    shore = module_from_spec(specification)
    specification.loader.exec_module(shore)
    returned,scenes = load_capture(shore,project,data,working)
    verified,core,pair,table,axes,high,dropped,coast,support = returned
    archive = dict(shore=shore.read(SHORE/"results.json"),without_date=shore.read(DATE/"results.json"))
    assert len(table)==30606 and archive["shore"]["references"]==165
    assert len(axes)==20 and dropped.sum()==55
    points = map_positions(pair,scenes)
    scores = table[:,axes]
    coastal = coast["gshhg_three_classes"]
    expected = archive["shore"]["outcomes"]["original"]["gshhg_three_classes"]["coastal_class_counts"]
    if {str(int(k)):int(v) for k,v in Counter(coastal).items()}!=expected:
        raise ValueError("Rebuilt baseline geography differs")
    results = {}
    for scope, family in (("original","with_date"),("combined","with_date"),("original","without_date")):
        keep = ~dropped if scope=="combined" else np.ones(len(table),dtype=bool)
        value = audit_scope(core,archive,pair,scenes,points,scores,coastal,high,keep,scope,family)
        results[f"{scope}_{family}"] = value
        print(scope,family,value["duplicate_charged_maximum_by_budget"],
              value["target_minimum_with_duplicates"],flush=True)
    return dict(reference_count=165, area_km2=archive["shore"]["nominal_area_km2"],target=TARGET,
                area_charge_cap=LIMIT, candidate_count=len(table),joint_support=support,
                historical_only=True,formal_confirmation_scored=False,
                inputs_sha256={p.name:shore.sha(p/"results.json") for p in (SHORE,DATE)},
                protocol_sha256=shore.sha(HERE/"PROTOCOL_ZH.md"),results=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    target = HERE/"results.json"
    if args.verify!=target.exists():
        raise FileExistsError("Use --verify exactly after recording the initial result")
    with TemporaryDirectory(prefix="west_shore_witness_",dir=args.data) as scratch:
        result = run(args.project,args.data,Path(scratch))
    body = (json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf8")
    if args.verify:
        if body!=target.read_bytes():
            raise ValueError("Recomputed aggregate differs")
        note = dict(anonymous_byte_exact=True,results_sha256=sha256(body).hexdigest(),
                    formal_confirmation_scored=False)
        (HERE/"verification.json").write_bytes((json.dumps(note,sort_keys=True,indent=2)+"\n").encode("utf8"))
    else:
        with target.open("xb") as out:
            out.write(body)


if __name__=="__main__":
    main()
