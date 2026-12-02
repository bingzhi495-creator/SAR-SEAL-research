"""Audit earlier-record evidence after the frozen true-phase 256 native gate."""

import argparse
from collections import Counter, defaultdict
import importlib.util
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC/"echo_native_confirmation"))
from confirm_native import DAYS, get, july, mask_banks, older_one, phase, prepare


HISTORY = ("no_records", "ship_or_unresolved", "one_nonship_day", "multiple_nonship_days")
ARMS = ("original", "one_date", "two_dates", "shuffled_two_dates")


def older_catalogue():
    service = PUBLIC/"historical_site_replay"/"study.py"
    spec = importlib.util.spec_from_file_location("previous_fixed_history", service)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    history, inventory = previous.catalogue()
    return previous, history, inventory


def restore_gate(data, project, scorer, old, first, recorded):
    import torch

    torch.set_num_threads(6)
    source = july.bootstrap(project)
    models, device = july.weights(source, data)
    day = "20200724"
    rd, refs, _, aff, inv = older_one(day, data, source, models, device, old)
    rd = rd[rd[:,0] >= first["wide"]]
    calls, x, use, _, _, info = phase.probe_calls(day, rd)
    np.testing.assert_array_equal(rd, calls)
    previous = recorded["july_observations"]
    assert info["common_single_chip_256"] == previous["same_aperture_support"]["common_single_chip_256"]
    roles = np.array([k for _,k in scorer.mark(calls,refs,aff,inv)])
    assert Counter(roles[use & np.isin(roles, phase.KNOWN)]) == previous["known_roles"]
    return phase.lock_cut(x[use & (roles == "tp"), phase.ARMS.index("phase256")])


def classify_history(history, points, rejected):
    tree, roles, days, _ = history
    groups = np.zeros(len(points), dtype=int)
    neighbor_counts = tree.query_ball_point(points,200)
    for i, ids in enumerate(neighbor_counts):
        if ids:
            groups[i] = (2 + (len(set(days[ids])) >= 2)) if np.all(roles[ids] == "nonship") else 1
    np.testing.assert_array_equal(groups >= 2, rejected["one_date"])
    np.testing.assert_array_equal(groups == 3, rejected["two_dates"])
    return groups


def policy_prefix(rows, initial):
    """Optimistic ship coverage and unavoidable costs at complete score ties."""
    covered = initial
    cost = explicit = 0
    points = [(covered.bit_count(),cost,explicit)]
    for _, same in groupby(sorted(rows, key=lambda r:-r[0]), key=lambda r:r[0]):
        for _, target, unavoidable, nonship in same:
            covered |= target
            cost += unavoidable
            explicit += nonship
        points.append((covered.bit_count(),cost,explicit))
    return np.asarray(points,dtype=int)


def potential(cases, target, budget):
    # Reference identities in different dates are independent events. Use offsets to
    # sum per-date event counts or apply one common score across the whole bank.
    all_rows, day_prefixes, offset, initial = [], [], 0, 0
    for calls, points, refs, tags, history in cases:
        ship_ids = {}
        for j,(k,_) in enumerate(refs):
            if k == "ship":
                ship_ids[j] = 1 << offset
                offset += 1
        neighborhood = cKDTree([p for _,p in refs]).query_ball_point(points,200)
        roles = np.array([k for k,_ in refs])
        day_grant, day_rows = 0, []
        for i,ids in enumerate(neighborhood):
            ships = sum(ship_ids[j] for j in ids if j in ship_ids)
            forced = not any(roles[j] in ("ship","uncertain") for j in ids)
            definite = forced and bool(ids)
            assert forced == (tags[i] in ("explicit_nonship","unmatched"))
            assert definite == (tags[i] == "explicit_nonship")
            if history[i]:
                day_grant |= ships
            else:
                day_rows.append((calls[i,0],ships,forced,definite))
        initial |= day_grant
        all_rows.extend(day_rows)
        day_prefixes.append(policy_prefix(day_rows,day_grant))
    joint = policy_prefix(all_rows,initial)
    assert len(day_prefixes) == 2
    separate = (day_prefixes[0][:,None,:] + day_prefixes[1][None,:,:]).reshape(-1,3)
    schemes = {}
    for name, points in (("common_score",joint),("each_date_score",separate)):
        both = {}
        for rule,j in (("all_unavoidable",1),("explicit_only",2)):
            max_hits = int(points[points[:,j] <= budget,0].max(initial=0))
            enough = points[points[:,0] >= target,j]
            both[rule] = dict(max_ships_at_area_budget=max_hits,
                              minimum_extras_at_target=int(enough.min()) if len(enough) else None)
        schemes[name] = both
    return dict(free_ships_near_any_earlier_record=initial.bit_count(), cumulative=schemes)


def strata(regions, codes, roles, use, names):
    totals=defaultdict(lambda:defaultdict(Counter))
    for r,h,k,valid in zip(regions,codes,roles,use,strict=True):
        totals[names[r]][HISTORY[h]][k]+=bool(valid)
    return {k:{h:{role:n for role,n in c.items() if n}
               for h,c in by_history.items() if sum(c.values())}
            for k,by_history in totals.items() if any(sum(c.values()) for c in by_history.values())}


def main(data, project):
    s,old,first,_=prepare(data,project)
    basis=PUBLIC/"echo_native_confirmation"
    earlier=get(basis/"calibration.json")
    later=get(basis/"results.json")
    gate=restore_gate(data,project,s,old,first,earlier)
    previous, history, inventory=older_catalogue()

    sys.path.insert(0,str(PUBLIC/"coastal_scope_density"))
    from shorelines import REGIONS, load_maps, point_classes

    pooled=defaultdict(lambda:defaultdict(list))
    cases=defaultdict(list)
    per_day={}
    totals=defaultdict(lambda:[0,0.])
    for day in DAYS:
        maps, maff,_,_,_=load_maps(day)
        per_day[day]={}
        for scope, (raw,refs,area,aff,inv) in mask_banks(day,data):
            assert maff==aff
            compact=raw[raw[:,0]>=first["compact"]]
            _,x,use,_,_,_=phase.probe_calls(day,compact)
            keep=(~use)|(x[:,phase.ARMS.index("phase256")]>=gate)
            original=np.array([k for _,k in s.mark(compact,refs,aff,inv)])
            accepted=np.array([k for _,k in s.mark(compact[keep],refs,aff,inv)])
            comparison=later["daily"][day][scope]["compact"]["fixed_old_first_stage"]
            assert Counter(original)==comparison["base"]
            assert Counter(accepted)==comparison["gate_phase256"]
            coords=np.asarray([q for _,q,_ in previous.xyz(compact,inv,aff)])
            veto=previous.veto(history,coords)
            classes=classify_history(history,coords,veto)
            east,north=aff*(compact[:,2]+.5,compact[:,1]+.5)
            both_maps={}
            for layer, land in maps.items():
                regions=point_classes(land,east,north)[0]
                both_maps[layer]=dict(
                    kept=strata(regions[keep], classes[keep], accepted, np.ones(len(accepted),bool), REGIONS),
                    removed=strata(regions,classes,original,~keep,REGIONS))
            n=sum(k=="ship" for k,_ in refs)
            totals[scope][0]+=n
            totals[scope][1]+=area
            scores={}
            for arm in ARMS:
                filtered=s.mark(compact[keep & ~veto[arm]],refs,aff,inv)
                pooled[scope][arm].extend(filtered)
                scores[arm]=s.summaries(filtered,n,area,{"full_gate_alarms":first["compact"]})
            cases[scope].append((compact[keep],coords[keep],refs,accepted,classes[keep]))
            per_day[day][scope]=dict(anchors=len(compact),phase_gate_outputs=int(keep.sum()),
                earlier_catalogue_veto=scores,shore_history=both_maps)
    summary={}
    for scope,arms in pooled.items():
        n,area=totals[scope]
        output={}
        for arm,rows in arms.items():
            sorted_rows=sorted(rows,key=lambda v:-v[0])
            output[arm]=s.summaries(sorted_rows,n,area,{"full_gate_alarms":first["compact"]})
        recorded=later["pooled"][scope]["compact"]["arms"]["gate_phase256"]
        assert output["original"]["ranking"]==recorded["ranking"]
        assert output["original"]["locked"]["full_gate_alarms"]["breakdown"]==recorded["all_outputs"]
        target=(4*n+4)//5
        budget=int(area//1000)
        summary[scope]=dict(reference_ships=n,area_km2=area,target=target,area_budget=budget,
                           policy=output,history_perfect_repair=potential(cases[scope],target,budget))
    result=dict(catalogue=inventory,days=per_day,combined=summary,
                applied_exact_frozen_coherent_gate=True,formal_confirmation_scored=False)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for name,data in summary.items():
        print(name,data["history_perfect_repair"],
              {k:v["locked"]["full_gate_alarms"]["breakdown"] for k,v in data["policy"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    main(a.data,a.project)
