"""Evaluate geography-only screening after the locked coherence and history gates."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "echo_native_confirmation"))
from confirm_native import DAYS, get, mask_banks, phase, prepare

RADII = (4, 10)
ARM_KEYS = ("base", "gshhg_land", "both_within_100m", "weak9", "weak21", "land_or_weak21", "land_and_weak21")
NAMES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def load_history():
    path = PUBLIC / "native_confirm_error_strata" / "audit.py"
    spec = importlib.util.spec_from_file_location("native_history_for_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def support_counts(mask, cells, half):
    h, w = mask.shape
    return np.array([np.count_nonzero(mask[max(0,y-half):min(h,y+half+1),
                                           max(0,x-half):min(w,x+half+1)])
                     for y, x in cells], dtype=int)


def uncertainty_masks(gshhg, both_100, small, big):
    weak9 = small*2 < 81
    weak21 = big*2 < 441
    return dict(
        base=np.zeros(len(gshhg),dtype=bool),
        gshhg_land=gshhg,
        both_within_100m=both_100,
        weak9=weak9, weak21=weak21,
        land_or_weak21=gshhg | weak21,
        land_and_weak21=gshhg & weak21,
    )


def counts(tags, arms):
    return {name:dict(Counter(tags[mask])) for name,mask in arms.items()}


def distance_bands(points, refs, tags):
    query = points[tags == "unmatched"]
    if not len(query):
        return {}
    distances = cKDTree(np.asarray([p for _,p in refs])).query(query)[0]
    assert np.all(distances > 200)
    bins = (distances <= 400, (distances > 400) & (distances <= 800), distances > 800)
    return dict(zip(("over200_atmost400", "over400_atmost800", "over800"), map(np.count_nonzero,bins)))


def verify_support(mask, cells, h, observations):
    dy, dx = np.mgrid[-h:h+1, -h:h+1]
    y, x = cells.T
    s = np.stack((y[:,None]+dy.ravel(),x[:,None]+dx.ravel()),axis=2)
    inside = ((s >= 0) & (s < mask.shape)).all(axis=2)
    exists = np.zeros(inside.shape,dtype=bool)
    r,c=s[inside].T
    exists[inside] = mask[r,c]
    assert np.array_equal(exists.sum(1),observations)


def run(data, project):
    h = load_history()
    scorer, old, first, _ = prepare(data,project)
    previous, catalogue, _ = h.older_catalogue()
    prior = get(PUBLIC/"native_confirm_error_strata"/"results.json")
    earlier = get(PUBLIC/"echo_native_confirmation"/"calibration.json")
    gate = h.restore_gate(data,project,scorer,old,first,earlier)
    phase_col = phase.ARMS.index("phase256")

    sys.path.insert(0,str(PUBLIC/"coastal_scope_density"))
    from shorelines import load_maps, point_classes

    by_day = {}
    collected = defaultdict(lambda:defaultdict(list))
    repairs = defaultdict(lambda:defaultdict(list))
    denom = defaultdict(lambda:[0,0.])
    verified = Counter()
    for day in DAYS:
        maps, maff,_,_,_ = load_maps(day)
        by_day[day]={}
        with np.load(data/"west_echo_only_route"/f"{day}_echo.npz",allow_pickle=False) as archive:
            for scope,(raw,refs,area,aff,inv) in mask_banks(day,data):
                assert aff==maff
                compact=raw[raw[:,0]>=first["compact"]]
                _, x, observed, _, _, _ = phase.probe_calls(day,compact)
                points=np.asarray([p for _,p,_ in previous.xyz(compact,inv,aff)])
                veto=previous.veto(catalogue,points)["two_dates"]
                keep=((~observed)|(x[:,phase_col]>=gate))&~veto
                admitted=compact[keep]
                points=points[keep]
                base=scorer.mark(admitted,refs,aff,inv)
                tags=np.asarray([k for _,k in base])
                target=prior["days"][day][scope]["earlier_catalogue_veto"]["two_dates"]
                n=sum(k=="ship" for k,_ in refs)
                assert scorer.summaries(base,n,area,{"full_gate_alarms":first["compact"]})==target
                verified["frozen_daily_scope"]+=1
                cells=admitted[:,1:].astype(int)
                mask=archive[f"{scope}_mask"]
                sky=tuple(support_counts(mask,cells,r) for r in RADII)
                for rad, sample in zip(RADII,sky):
                    verify_support(mask,cells,rad,sample)
                    verified[f"explicit_water_support_{rad*2+1}"]+=len(cells)
                xc,yc=aff*(admitted[:,2]+.5,admitted[:,1]+.5)
                ne, nd=point_classes(maps["natural_earth"],xc,yc)
                gs, gd=point_classes(maps["gshhg_full"],xc,yc)
                branches=uncertainty_masks(gs==2,(nd<=100)&(gd<=100),*sky)
                assert tuple(branches)==ARM_KEYS
                scores={}
                for name,drop in branches.items():
                    marked=scorer.mark(admitted[~drop],refs,aff,inv)
                    collected[scope][name].extend(marked)
                    scores[name]=scorer.summaries(marked,n,area,{"frozen":first["compact"]})
                geometry=branches["land_or_weak21"]
                repair_cases={"uncertain_ground_support":geometry,
                    "unmatched_assessed_for_free":tags=="unmatched",
                    "uncertain_ground_and_unmatched":geometry|(tags=="unmatched")}
                for k, flags in repair_cases.items():
                    repairs[scope][k].append((admitted,points,refs,tags,flags))
                denom[scope][0]+=n
                denom[scope][1]+=area
                by_day[day][scope]=dict(ref_ships=n,area_km2=area,
                    geometry_deleted_roles_before_rematching=counts(tags,branches),
                    unresolved_neighbor_distance_m=distance_bands(points,refs,tags),
                    chart_disagreement_roles=counts(tags,{"gshhg_land_only":(gs==2)&(ne!=2),
                                                         "any_coastal_disagreement":ne!=gs}),
                    outcomes=scores)

    output={}
    for scope,arms in collected.items():
        n,area=denom[scope]; t=(4*n+4)//5
        budget=int(area//1000)
        result={k:scorer.summaries(sorted(v,key=lambda z:-z[0]),n,area,{"frozen":first["compact"]})
                for k,v in arms.items()}
        expected=prior["combined"][scope]["policy"]["two_dates"]
        assert result["base"]["ranking"]==expected["ranking"]
        assert result["base"]["locked"]["frozen"]==expected["locked"]["full_gate_alarms"]
        verified["frozen_pooled_scope"]+=1
        holds={}
        for key in ("unresolved_neighbor_distance_m","geometry_deleted_roles_before_rematching"):
            measured=[by_day[d][scope][key] for d in DAYS]
            if key.startswith("unresolved"):
                holds[key]=dict(sum((Counter(v) for v in measured),Counter()))
            else:
                holds[key]={arm:dict(sum((Counter(v[arm]) for v in measured),Counter())) for arm in ARM_KEYS}
        upper={}
        for key,cases in repairs[scope].items():
            limit=h.potential(cases,t,budget)
            upper[key]=dict(free_reference_ships=limit["free_ships_near_any_earlier_record"],
                            cumulative=limit["cumulative"])
        output[scope]=dict(ref_ships=n,area_km2=area,target=t,area_budget=budget,outcomes=result,
                           optimistic_repair=upper,**holds)
    data_out=dict(by_day=by_day,pooled=output,checks=verified,formal_confirmation_scored=False)
    (HERE/"results.json").write_text(json.dumps(data_out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(dict(verified),flush=True)
    for name,q in output.items():
        print(name,q["unresolved_neighbor_distance_m"],
          {k:(v["locked"]["frozen"]["tp"],v["locked"]["frozen"]["fp"]) for k,v in q["outcomes"].items()},flush=True)
        print(q["optimistic_repair"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    run(a.data,a.project)

