"""Test dependence of a geographic historical upper bound on date and assigned coast class."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ORIGIN = PUBLIC/"west_geographic_multiaxis_budget"
spec = spec_from_file_location("west_coast_upper_source",ORIGIN/"study.py")
source = module_from_spec(spec)
spec.loader.exec_module(source)

SEED = 280613
TRUE = "actual_coast_with_date"
UNDATED = "actual_coast_without_date"
PLACEBO = "permuted_coast_with_date"


def memberships(available, raw_high, days):
    neutral = [tuple(row)+(bool(high),) for row,high in zip(available,raw_high,strict=True)]
    anchored = [key+(str(day),) for key,day in zip(neutral,days,strict=True)]
    return neutral,anchored


def permute(coast, strata):
    groups = defaultdict(list)
    for i,key in enumerate(strata):
        groups[key].append(i)
    random = np.random.default_rng(SEED)
    swapped = coast.copy()
    for key,ids in sorted(groups.items()):
        before = coast[ids]
        swapped[ids] = random.permutation(before)
        np.testing.assert_array_equal(np.bincount(before,minlength=3),
                                      np.bincount(swapped[ids],minlength=3))
    moved = int(np.count_nonzero(coast!=swapped))
    return swapped,dict(seed=SEED,block_count=len(groups),changed_candidates=moved,
                        total_candidates=len(coast),all_block_class_counts_preserved=True)


def add_coast(keys, coast):
    return [key+(int(c),) for key,c in zip(keys,coast,strict=True)]


def score_budget(verified, core, scores, role, keys, graph, positive):
    forced = core.forced_sets(scores,role,keys,positive,source.CHARGE)
    curve = core.shared_curve(forced,graph,source.CAP)
    minimum = verified.minimum_cost(forced,graph,target=source.TARGET,limit=32)
    if (minimum["certified_minimum"] is not None and
            (minimum["certified_minimum"]<=source.CAP) != (curve["matched_by_shared_budget"][-1]>=source.TARGET)):
        raise ValueError("Exact quota curve and integer certificate disagree")
    return dict(**curve,minimum_charged_for_132=minimum,distinct_strata=len(set(keys))),forced


def cross_date_cost(with_date, no_date, positive, days, roles):
    newly_blocked = Counter()
    by_charge = Counter()
    all_new_rows = set()
    n_changed = 0
    for row, scoped, shared in zip(positive,with_date,no_date,strict=True):
        if not scoped<=shared:
            raise ValueError("Removing date must retain all prior forced-negative relations")
        extra = shared-scoped
        if any(days[j]==days[row] for j in extra):
            raise ValueError("A newly forced relationship must cross acquisition dates")
        if extra:
            n_changed += 1
            all_new_rows.update(extra)
            by_charge.update(roles[j] for j in extra)
        if len(scoped)<=source.CAP<len(shared):
            newly_blocked[str(days[row])] += 1
    return dict(positive_candidate_rows_with_added_requirement=n_changed,
                distinct_newly_forced_charged_rows=len(all_new_rows),
                new_cross_date_requirements_by_role=dict(by_charge),
                positive_rows_moving_individually_beyond_cap_by_date=dict(newly_blocked))


def run(project,data,working):
    verified,core,pair,full,axes,high,_,coasts,support = source.capture(project,data,working)
    archive = source.read(ORIGIN/"results.json")
    role = pair["roles"]
    days = pair["days"]
    coast = coasts["gshhg_three_classes"]
    if len(full)!=30606 or len(role)!=len(days) or len(days)!=len(coast):
        raise ValueError("Unexpected full historical candidate population")
    expected = archive["outcomes"]["original"]["gshhg_three_classes"]
    frequencies = {str(int(k)):int(v) for k,v in Counter(coast).items()}
    if frequencies!=expected["coastal_class_counts"] or archive["references"]!=165:
        raise ValueError("Archived shoreline counts or ship denominator changed")
    scores = full[:,axes]
    positive = np.flatnonzero(role=="ship_neighbor")
    graph = pair["graph"][positive]
    keys,dated_keys = memberships(np.isfinite(scores),full[:,0]>=high,days)
    shuffled,shuffle_info = permute(coast,dated_keys)
    if shuffle_info["changed_candidates"]==0:
        raise ValueError("Placebo failed to move any geographic classes")
    fixed = {TRUE:add_coast(dated_keys,coast),UNDATED:add_coast(keys,coast),
             PLACEBO:add_coast(dated_keys,shuffled)}
    results,facets = {},{}
    for name,membership in fixed.items():
        results[name],facets[name] = score_budget(verified,core,scores,role,membership,graph,positive)
        print(name,results[name]["matched_by_shared_budget"],results[name]["minimum_charged_for_132"],flush=True)
    actual = results[TRUE]
    if (actual["matched_by_shared_budget"]!=expected["shared_capacity_0_to_3"]
            or actual["minimum_charged_for_132"]!=expected["minimum_charged_for_132"]
            or actual["distinct_strata"]!=expected["distinct_score_strata"]):
        raise ValueError("Published genuine shoreline/date result did not reproduce")
    if any(a>b for a,b in zip(results[UNDATED]["matched_by_shared_budget"],
                              actual["matched_by_shared_budget"],strict=True)):
        raise ValueError("Removing date as a free stratum cannot improve a monotone bound")
    return dict(protocol_sha256=source.sha(HERE/"PROTOCOL_ZH.md"),
                prior_geographic_receipt_sha256=source.sha(ORIGIN/"results.json"),
                candidates=len(full),references=archive["references"],area_km2=archive["nominal_area_km2"],
                unchanged_available_mode_by_date=support,number_of_unchanged_score_axes=len(axes),
                targets=dict(ships=source.TARGET,shared_charge_cap=source.CAP),
                gshhg_class_counts=frequencies,placebo=shuffle_info,
                date_removal=cross_date_cost(facets[TRUE],facets[UNDATED],positive,days,role),
                outcomes=results,retrospective_capacity_only=True,formal_confirmation_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    path = HERE/"results.json"
    if path.exists()!=args.verify:
        raise ValueError("Keep the first result and use --verify to reproduce it")
    with TemporaryDirectory(prefix="west_coast_date_control_",dir=args.data) as work:
        result = run(args.project,args.data,Path(work))
    body = (json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if args.verify:
        if path.read_bytes()!=body:
            raise ValueError("Independent rerun differs in the historical capacity")
        verification = dict(byte_exact={"results.json":sha256(body).hexdigest()},
                            formal_confirmation_scored=False)
        (HERE/"verification.json").write_bytes((json.dumps(verification,sort_keys=True,indent=2)+"\n").encode())
    else:
        path.write_bytes(body)


if __name__ == "__main__":
    main()
