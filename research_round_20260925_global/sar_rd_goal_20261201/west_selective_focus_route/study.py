"""Replay RD area routing and independently computed focused detections."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from route import Footprint, area_prefix, covered_targets, first_covered, group_ends, plans, verify_prefix

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"paired_dense_teacher"
EARLY = ("20200719","20200724")
LATER = ("20200824","20200910")
BUDGETS = (100,250,500,1000,2000)
SCORE = None


def read(path):
    return json.loads(path.read_bytes())


def save(name, data):
    (HERE/name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def setup(project):
    global SCORE
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    for folder in (HERE.parent/"within_scene_context", HERE.parent/"dense_polar_channels",
                   HERE.parent/"focused_identity_full_sea"):
        sys.path.insert(0,str(folder))
    import assessment as reference
    SCORE = reference
    SCORE.scan.geolibs()


def masks_to_plane(domains):
    begin = np.array(list(domains))
    end = begin+np.array([m.shape for m in domains.values()])
    # Largest nominal centered half-width is 32 grid cells.
    low = begin.min(0)-32
    high = end.max(0)+32
    plane = np.zeros(tuple(high-low),bool)
    for top_left, mask in domains.items():
        r,c = np.array(top_left)-low
        h,w = mask.shape
        plane[r:r+h,c:c+w] = mask
    assert plane.sum() == sum(int(v.sum()) for v in domains.values())
    return plane, low


def scope_inputs(day, scope, data):
    from context import masks
    from train_scan import retained, split, adapt

    if scope == "cal":
        _, entries, aff, inv = adapt.read_truth(day,data)
        kept = retained(entries,data/"dense_polar_channels"/day)
        refs = [(k,p) for k,p,r,c in kept if split(day,r,c)=="cal" and adapt.inside(r,c)]
        area = read(SOURCE/f"scan_{day}.json")["area_km2"]
    else:
        sets,aff,inv = SCORE.reference_sets(day,data)
        name = "external_supported" if scope=="sub" else "full_supported"
        refs,area = sets[name]

    dom = masks(data,day,scope)
    plane, low = masks_to_plane(dom)
    assert int(plane.sum()) == round(area/.0004)
    suffix = "_sub" if scope=="sub" else ""
    with np.load(data/SOURCE.name/f"{day}{suffix}_calls.npz", allow_pickle=False) as ar:
        base, focus = ar["ordinary"], ar["focused_teacher"]
    for calls in (base, focus):
        assert np.all(np.diff(calls[:,0])<=0)
        loc = calls[:,1:].astype(int)-low
        assert plane[loc[:,0],loc[:,1]].all()
    return refs, area, aff, inv, base, focus, plane, low


def spatial_support(refs, aff, inv, water, low):
    from pyproj import Transformer
    from score_ground import xyz as ecef

    points = np.array([p for k,p in refs if k=="ship"])
    a,b,c = points.T
    lon,lat = np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
    forward = Transformer.from_crs(4326,inv.source_crs,always_xy=True)
    xy = forward.transform(lon,lat)
    centers = np.flip(np.floor(np.column_stack((~aff)*xy)).astype(int),axis=1)
    y,x = np.mgrid[-12:13,-12:13]
    deltas = np.column_stack([y.ravel(),x.ravel()])
    possible = []
    for center, ship in zip(centers,points):
        cells = center+deltas
        rc = cells-low
        inside = ((rc>=0)&(rc<water.shape)).all(1)
        visible = np.zeros(len(cells),bool)
        visible[inside] = water[rc[inside,0],rc[inside,1]]
        lons,lats = inv.transform(*(aff*(cells[:,1]+.5,cells[:,0]+.5)))
        ground = np.asarray([ecef(y,x) for x,y in zip(lons,lats)])
        dist = np.linalg.norm(ground-ship,axis=1)
        assert np.all(dist[np.abs(deltas).max(1)==12]>200)
        possible.append(cells[visible&(dist<=200)])
    return centers, possible


def route_exposure(prefix, footprint, centers, tolerance):
    wet, nominal = footprint.workload(prefix)
    return dict(windows=prefix, valid_cells=wet, nominal_cells=nominal,
                center_hits=covered_targets(centers,prefix), radius_upper=covered_targets(tolerance,prefix))


def outcomes(day, scope, data, lock):
    refs, area, aff, inv, rd, focus, valid, low = scope_inputs(day,scope,data)
    n = sum(k=="ship" for k,_ in refs)
    eval_area = round(area/.0004)
    ctr, halos = spatial_support(refs,aff,inv,valid,low)
    output = {"scope":scope, "ships":n, "area_km2":area, "assessable_cells":eval_area,
              "cases":{},"checked_prefixes":0}
    rows = {"rd":SCORE.mark(rd,refs,aff,inv), "focus":SCORE.mark(focus,refs,aff,inv)}
    minima = {}
    orig_xy = set(map(tuple,rd[:,1:].astype(int)))
    novel = np.array([tuple(p) not in orig_xy for p in focus[:,1:].astype(int)],bool)
    for name, scores, rect in plans(rd):
        g = group_ends(scores)
        footprint = Footprint(valid,low,rect)
        for small in (1,min(20,len(rect))):
            verify_prefix(footprint,rect,small)
            output["checked_prefixes"] += 1
        cfirst = footprint.rank_at(ctr)
        jfirst = np.array([first_covered(footprint.rank_at(h)) for h in halos])
        ffirst = footprint.rank_at(focus[:,1:])
        bound = {"centers":cfirst,"radius":jfirst}
        minima[name] = (scores,footprint.water,footprint.nominal,bound)
        prefixes = {str(b):area_prefix(footprint.water,g,eval_area*b//10000) for b in BUDGETS}
        prefixes["prior_rd_recall"] = int(np.searchsorted(-scores,-lock["ordinary"]["cal_recall80"],side="right"))
        output["cases"][name] = {}
        for setting,prefix in prefixes.items():
            selected = (ffirst>0)&(ffirst<=prefix)
            key = name+"_"+setting
            route = route_exposure(prefix,footprint,cfirst,jfirst)
            route["available_focused_peaks"] = int(selected.sum())
            route["focused_peaks_at_distinct_coordinates"] = int((selected&novel).sum())
            rows[key] = SCORE.mark(focus[selected],refs,aff,inv)
            assert sum(k=="tp" for _,k in rows[key]) <= route["radius_upper"]
            output["cases"][name][setting] = route
    return output, rows, minima


def same_threshold(values, target, name):
    candidates = []
    for scores,_,_,ranks in values:
        idx = ranks[name][ranks[name]>0]-1
        candidates.extend(scores[idx])
    if len(candidates)<target:
        return None
    cut = float(sorted(candidates,reverse=True)[target-1])
    results = []
    for scores, water, nominal, ranks in values:
        p = int(np.searchsorted(-scores,-cut,side="right"))
        results.append(dict(windows=p,valid_cells=int(water[p]),nominal_cells=int(nominal[p]),
                            center_hits=covered_targets(ranks["centers"],p),
                            radius_upper=covered_targets(ranks["radius"],p)))
    assert sum(item["center_hits" if name=="centers" else "radius_upper"] for item in results)>=target
    return dict(common_threshold=cut, per_day=dict(zip(LATER,results)), aggregate=dict(sum_counters(results)))


def sum_counters(values):
    totals = Counter()
    for row in values:
        totals.update(row)
    return totals


def calibration_scores(rows, n, area):
    return {name:SCORE.perf(sorted(values,key=lambda x:-x[0]),n,area)[0] for name,values in rows.items()}


def align_pooled(rows, locks, n, area):
    result = {}
    for name, values in rows.items():
        tag = "ordinary" if name == "rd" else "focused_teacher"
        frozen = {("full_"+k):v for k,v in locks["base"][tag].items()}
        if name not in ("rd","focus"):
            frozen.update(locks["routed"][name])
        result[name] = SCORE.summaries(sorted(values,key=lambda x:-x[0]),n,area,frozen)
    return result


def run(data, project, stage):
    setup(project)
    late = stage=="late"
    locks_file = HERE/"thresholds.json"
    if late:
        sha = hashlib.sha256(locks_file.read_bytes()).hexdigest()
        registered = read(locks_file)
    else:
        registered = {"base":read(SOURCE/"thresholds.json")["locks"]}
    track = defaultdict(lambda:defaultdict(list))
    mins = defaultdict(lambda:defaultdict(list))
    daily = {}
    for day in (LATER if late else EARLY):
        daily[day] = {}
        for scope in (("full", "sub") if late else ("cal",)):
            record, rows, minima = outcomes(day,scope,data,registered["base"])
            daily[day][scope] = record
            if late:
                record["metrics"] = align_pooled(rows, registered, record["ships"],record["area_km2"])
                for k,v in minima.items():
                    mins[scope][k].append(v)
            for name, entries in rows.items():
                track[scope][name].extend(entries)
            print(day,scope,record["ships"],record["assessable_cells"],flush=True)
    if not late:
        cal = [r["cal"] for r in daily.values()]
        n = sum(v["ships"] for v in cal)
        area = sum(v["area_km2"] for v in cal)
        assert n==88 and abs(area-1230.6768)<1e-7
        registered["routed"] = calibration_scores(track["cal"],n,area)
        for name,tag in (("rd","ordinary"),("focus","focused_teacher")):
            assert registered["routed"][name]==registered["base"][tag]
        save("thresholds.json",registered)
        save("calibration.json",daily)
        return
    pooled = {}
    old = read(SOURCE/"pooled.json")
    for scope, arms in track.items():
        group = [d[scope] for d in daily.values()]
        n = sum(x["ships"] for x in group)
        area = sum(x["area_km2"] for x in group)
        counts = sum(x["assessable_cells"] for x in group)
        models = align_pooled(arms,registered,n,area)
        cases = {rule:{budget:dict(sum_counters(d["cases"][rule][budget] for d in group))
                       for budget in group[0]["cases"][rule]} for rule in group[0]["cases"]}
        target = (4*n+4)//5
        minima = {rule:{k:same_threshold(sets,target,k) for k in ("centers","radius")}
                  for rule,sets in mins[scope].items()}
        earlier = old["full_supported" if scope=="full" else "external_supported"]
        for fresh, prior in (("rd","ordinary"),("focus","focused_teacher")):
            summary = models[fresh]
            assert summary["ranking"]==earlier["models"][prior]["ranking"]
            assert {k[5:]:v for k,v in summary["locked"].items()}==earlier["models"][prior]["locked"]
        pooled[scope] = dict(ships=n,area_km2=area,assessable_cells=counts,workload=cases,minimum_ranked_route=minima,
                             target_ships=target,models=models)
    assert hashlib.sha256(locks_file.read_bytes()).hexdigest()==sha
    save("results.json",dict(policy_bps=BUDGETS,prior_cut=registered["base"]["ordinary"]["cal_recall80"],
                            july_lock_sha256=sha,pooled=pooled))
    for day, studies in daily.items():
        save(f"scores_{day}.json",studies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("cal","late"))
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    args = parser.parse_args()
    run(args.data,args.project,args.stage)
