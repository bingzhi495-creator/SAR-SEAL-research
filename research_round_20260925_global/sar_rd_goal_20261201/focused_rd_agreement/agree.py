"""Reconcile locked RD and focused calls per reference; publish only anonymous totals."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "paired_dense_teacher"
spec = importlib.util.spec_from_file_location("length_reference", HERE.parent / "length_recall_audit" / "verify.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
DAYS = ("20200824", "20200910")
STUDENTS = ("ordinary", "aligned_teacher")
FOCUS = "focused_teacher"
POINTS = ("cal_recall80", "cal_strict")
SCOPES = ("full_supported", "external_supported")
CLASSES = ("tp", "explicit_nonship", "duplicate", "unmatched", "ignored")


def read(path):
    return json.loads(path.read_bytes())


def external_refs(day, data, refs, affine):
    forward = reference.common(day)[-2]
    xyz = np.asarray([r[1] for r in refs])
    lon = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
    lat = np.rad2deg(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    col, row = np.floor((~affine) * forward.transform(lon, lat)).astype(int)
    result = []
    with np.load(data / "multidate_dense_control" / (day+"_domain.npz")) as z:
        for event, r, c in zip(refs, row, col):
            r0, c0 = r//512*512, c//512*512
            if z[f"{r0}_{c0}"][r-r0, c-c0]:
                result.append(event)
    return result


def locate(calls, affine, inverse):
    lon, lat = inverse.transform(*(affine*(calls[:, 2]+.5, calls[:, 1]+.5)))
    return reference.cart(lon, lat)


def evaluate(points, refs):
    positions = np.stack([event[1] for event in refs])
    by_site = Counter()
    possible_sources = []
    ship_hits = set()
    labels = []
    ties = 0
    for p, ids in zip(points, cKDTree(positions).query_ball_point(points, r=200.)):
        dist = {i:float(np.linalg.norm(p-positions[i])) for i in ids}
        ids = sorted(ids, key=lambda i:(dist[i], i))
        ship = [refs[i][0] for i in ids if refs[i][2]=="ship"]
        single = next((s for s in ship if s not in ship_hits), None)
        if single is not None:
            label = "tp"
            ship_hits.add(single)
        elif ship:
            label = "duplicate"
        elif any(refs[i][2]=="uncertain" for i in ids):
            label = "ignored"
        elif ids:
            assert all(refs[i][2]=="nonship" for i in ids)
            label = "explicit_nonship"
            by_site[refs[ids[0]][0]] += 1
            possible_sources.append(frozenset(refs[i][0] for i in ids))
            ties += int(len(ids)>1 and dist[ids[0]]==dist[ids[1]])
        else:
            label = "unmatched"
        labels.append(label)
    return dict(points=points, ship_hits=ship_hits, nearest=by_site, options=possible_sources,
                ledger=Counter(labels), ties=ties)


def partition(universe, left, right):
    assert (left | right)<=universe
    return dict(both=len(left&right), rd_only=len(left-right),
                focused_only=len(right-left), neither=len(universe-(left|right)))


def options(result):
    sets = result["options"]
    mandatory = {next(iter(v)) for v in sets if len(v)==1}
    possible = set().union(*sets)
    return mandatory, possible


def exact_bounds(left, right):
    """Enumerate ambiguity only within disjoint connected sets of reference events."""
    neighbors = {}
    for choice in left+right:
        for s in choice:
            neighbors.setdefault(s,set()).update(choice)
    components = []
    while neighbors:
        seed = next(iter(neighbors))
        group, work = {seed}, [seed]
        while work:
            new = neighbors.pop(work.pop())-group
            group.update(new)
            work.extend(new)
        components.append(group)
    extrema = np.zeros((4,2),int)
    def allocations(choices, ordered):
        states = {tuple(0 for _ in ordered)}
        ids = {s:i for i,s in enumerate(ordered)}
        for choice in choices:
            if not choice.intersection(ids):
                continue
            assert choice<=ids.keys()
            following = set()
            for state in states:
                for s in choice:
                    nxt = list(state)
                    nxt[ids[s]] += 1
                    following.add(tuple(nxt))
            states = following
        return states
    for group in components:
        ordered = sorted(group)
        a = allocations(left,ordered)
        b = allocations(right,ordered)
        outcomes = []
        for p in a:
            for q in b:
                total_p = sum(v>0 for v in p)
                total_q = sum(v>0 for v in q)
                shared = sum(u>0 and v>0 for u,v in zip(p,q))
                removable = sum(u for u,v in zip(p,q) if v==0)
                outcomes.append((total_p,total_q,shared,removable))
        values = np.asarray(outcomes)
        extrema += np.stack([values.min(0),values.max(0)],axis=1)
    return {metric:dict(min=int(low),max=int(high)) for metric,(low,high) in zip(
        ("rd_distinct","focused_distinct","common_sites","rd_reports_unseen_by_focus"),extrema)}


def model_counts(result):
    fixed, possible = options(result)
    near = result["nearest"]
    reports = sum(near.values())
    assert reports==result["ledger"]["explicit_nonship"] and fixed<=set(near)<=possible
    assert len(near)<=min(reports,len(possible))
    return dict(**{k:result["ledger"][k] for k in CLASSES}, total=sum(result["ledger"].values()),
                distinct_nearest=len(near), single_report_sites=sum(c==1 for c in near.values()),
                multisignal_sites=sum(c>1 for c in near.values()),
                extra_nonship_reports_vs_nearest_distinct=reports-len(near),
                multi_reference_reports=sum(len(s)>1 for s in result["options"]),
                nearest_distance_exact_ties=result["ties"],
                fixed_distinct_lower=len(fixed), possible_distinct_upper=min(reports,len(possible)))


def agreement(refs, rd, focused):
    ships, nonships = ({r[0] for r in refs if r[2]==k} for k in ("ship", "nonship"))
    ls, rs = set(rd["nearest"]), set(focused["nearest"])
    rd_must, rd_may = options(rd)
    fo_must, fo_may = options(focused)
    table = partition(nonships,ls,rs)
    table.update(common_sites_guaranteed=len(rd_must&fo_must),
                 common_sites_possible_upper=min(len(rd_may&fo_may),len(rd["options"]),len(focused["options"])),
                 rd_reports_own_nearest_shared=sum(rd["nearest"][s] for s in ls&rs),
                 focused_reports_own_nearest_shared=sum(focused["nearest"][s] for s in ls&rs))
    # Discard if the same nonship is unseen by the focus detector, given oracle reference attribution.
    # Necessary / possible flags allow every ambiguous call to choose a single compatible source.
    table.update(rd_reports_whose_source_unseen_by_focus_guaranteed=sum(not (s&fo_may) for s in rd["options"]),
                 rd_reports_whose_source_unseen_by_focus_possible_upper=sum(not s<=fo_must for s in rd["options"]),
                 rd_reports_whose_nearest_is_focus_unseen=sum(rd["nearest"][s] for s in ls-rs))
    bounds = exact_bounds(rd["options"],focused["options"])
    assert table["common_sites_guaranteed"]<=bounds["common_sites"]["min"]<=table["both"]<=bounds["common_sites"]["max"]<=table["common_sites_possible_upper"]
    assert table["rd_reports_whose_source_unseen_by_focus_guaranteed"]<=bounds["rd_reports_unseen_by_focus"]["min"]<=table["rd_reports_whose_nearest_is_focus_unseen"]<=bounds["rd_reports_unseen_by_focus"]["max"]<=table["rd_reports_whose_source_unseen_by_focus_possible_upper"]
    table["exact_bounds_over_all_single_assignments"] = bounds
    rpoints, fpoints = rd["points"], focused["points"]
    keep = (cKDTree(fpoints).query(rpoints,k=1)[0]<=200.) if len(fpoints) else np.zeros(len(rpoints), bool)
    gated = evaluate(rpoints[keep],refs)
    return dict(ships=partition(ships,rd["ship_hits"],focused["ship_hits"]), nonship_sites=table,
                models=dict(rd=model_counts(rd), focused=model_counts(focused)),
                requires_focused_call_within_200m=model_counts(gated))


def add_tree(left, right):
    if isinstance(left, dict):
        assert left.keys()==right.keys()
        return {k:add_tree(left[k],right[k]) for k in left}
    return left+right


def run(data):
    locks = read(SRC/"thresholds.json")["locks"]
    days = {}
    pooled = {}
    for day in DAYS:
        source_scores = read(SRC/f"scores_{day}.json")
        original, affine, inverse = reference.reference(day,data)
        refs = [r for r in original if r[-1]]
        slices = {"full_supported":refs, "external_supported":external_refs(day,data,refs,affine)}
        result = {}
        for scope, events in slices.items():
            counts = Counter(r[2] for r in events)
            old = source_scores[scope]
            assert counts==old["roles"] and len({r[0] for r in events})==sum(counts.values())
            suffix = "_sub" if scope=="external_supported" else ""
            entry = dict(area_km2=old["area_km2"], reference=dict(counts), operating_points={})
            with np.load(data / SRC.name / f"{day}{suffix}_calls.npz") as calls:
                for point in POINTS:
                    models = {}
                    for arm in (*STUDENTS,FOCUS):
                        raw = calls[arm]
                        assert np.all(raw[1:,0]<=raw[:-1,0])
                        cut = locks[arm][point]
                        selected = raw[raw[:,0]>=cut]
                        assigned = evaluate(locate(selected,affine,inverse),events)
                        check, labels = reference.assignments(raw,events,affine,inverse,cut)
                        assert set(check)==assigned["ship_hits"]
                        assert Counter(k for _,k in labels)==assigned["ledger"]==old["models"][arm]["locked"][point]["breakdown"]
                        models[arm] = assigned
                    entry["operating_points"][point] = {arm:agreement(events,models[arm],models[FOCUS]) for arm in STUDENTS}
            result[scope] = entry
            pooled[scope] = add_tree(pooled[scope],entry) if scope in pooled else entry
        days[day] = result
    out = dict(date_scopes=days, pooled_scope=pooled, locked_thresholds={k:{p:locks[k][p] for p in POINTS} for k in (*STUDENTS,FOCUS)},
               checks="Every date, scope, detector and locked point reconciled to the source ledger and independent reference assignment.",
               status="Retrospective development agreement, focused view required for cross-view diagnostics.")
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
