"""Search native-derived RD for sparse positions outside the entire prior pool."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SHORT = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_short_vh_support/short_support.py")))
DAYS = SHORT.DATES
ARMS = ("power", "guard")
MAX_VERIFY = 64
BUDGET = 24
EXCLUSION = 11  # 20 m grid


def sort_rows(rows):
    return rows[np.lexsort((rows[:,2], rows[:,1], -rows[:,0]))]


def nms(rows, radius):
    if not len(rows):
        return rows
    tree = cKDTree(rows[:,1:])
    active = np.ones(len(rows), bool)
    keep = []
    for i in range(len(rows)):
        if active[i]:
            keep.append(i)
            collides = tree.query_ball_point(rows[i,1:], radius)
            active[collides] = False
    return rows[keep]


def joint_limit(rows, budget):
    if len(rows) <= budget:
        return rows
    return rows[rows[:,0] > rows[budget,0]]


def window_sum(field, width):
    return uniform_filter(field, size=width, mode="constant") * (width * width)


def scores(vv, vh, support):
    data = np.where(support, (vv.astype(float)+vh)/2, 0.)
    hits = support.astype(float)
    core_n = np.rint(window_sum(hits, 3))
    ring_n = np.rint(window_sum(hits, 15) - window_sum(hits, 5))
    tested = support & (core_n>=5) & (ring_n>=120)
    core = window_sum(data, 3) / np.maximum(core_n, 1.)
    ring = (window_sum(data, 15)-window_sum(data, 5)) / np.maximum(ring_n, 1.)
    return dict(power=np.where(tested,core,-np.inf), guard=np.where(tested,core-ring,-np.inf))


def search_raster(data, r, day, calls):
    folder=data/"dense_polar_channels"/day
    metadata=r.engine.audit.read(r.engine.audit.ordinary(folder/"grid.json"))
    old=cKDTree(calls[:,1:])
    candidates={name:[] for name in ARMS}
    support_count=0
    for name in metadata["files"]:
        with np.load(r.engine.audit.ordinary(folder/name),allow_pickle=False) as f:
            domain, off, core = f["domain"],f["offset"],f["core"]
            response=scores(f["vv"],f["vh"],domain)
        a,b,h,w=core
        support_count+=int(domain[a:a+h,b:b+w].sum())
        for key, field in response.items():
            mx=maximum_filter(field, size=9,mode="constant",cval=-np.inf)
            lr,lc=np.where((field[a:a+h,b:b+w]==mx[a:a+h,b:b+w]) &
                           np.isfinite(field[a:a+h,b:b+w]))
            local=np.column_stack((lr+a,lc+b))
            global_pos=local+off
            consider=old.query(global_pos)[0]>EXCLUSION
            subset=local[consider]
            candidates[key].append(np.column_stack((field[subset[:,0],subset[:,1]],global_pos[consider])))
    chosen={mode:nms(sort_rows(np.vstack(batches)),12) for mode,batches in candidates.items()}
    for v in chosen.values():
        assert len(np.unique(v[:,1:],axis=0))==len(v)
        assert np.all(old.query(v[:,1:])[0]>EXCLUSION)
    return chosen,support_count


def confirmed_short(r, project, data, day, tables):
    positions, inv=np.unique(np.vstack([a[:,1:] for a in tables.values()]).astype(int),
                             axis=0,return_inverse=True)
    _, windows, _ = SHORT.measure_support(r,project,data,day,positions)
    good=windows[(64,17)]["finite_nonzero"][inv]
    i=0
    out={}
    for k,rows in tables.items():
        out[k] = rows[good[i:i+len(rows)]]
        i+=len(rows)
    return out


def prepare(r, project, data, day):
    original=r.engine.original(data,day,"full")
    proposals, support=search_raster(data,r,day,original)
    physical=confirmed_short(r,project,data,day,{
        **{k:v[:MAX_VERIFY] for k,v in proposals.items()},
        "ordinary_low":original[original[:,0]<r.CUT][:MAX_VERIFY]})
    diagnostics=dict(raster_support_20m_cells=support,original_candidates=len(original),
                     novel_sparse={k:len(v) for k,v in proposals.items()},
                     verified_short={k:len(v) for k,v in physical.items()})
    print(day,diagnostics,flush=True)
    return original,proposals,physical,diagnostics


def common_threshold(early, mode):
    floors=[float(d[2][mode][BUDGET,0]) for d in early.values() if len(d[2][mode])>BUDGET]
    return max(floors,default=None)


def relative_summary(graph, base, incoming):
    current=set(zip(*base[:,1:].T))
    assert not any((row,col) in current for row,col in incoming[:,1:])
    ordered=incoming.copy()
    if len(ordered):
        ordered[:,0]=base[:,0].min()-1-np.arange(len(ordered))/max(1,len(ordered))
    original=graph.mark(base)
    joined=graph.mark(np.vstack((base,ordered)))
    assert joined[:len(base)]==original
    new_marks=joined[len(base):]
    chosen=Counter(x[1] for x in new_marks)
    old=Counter(x[1] for x in original)
    return dict(grounded_old=dict(old), added=dict(chosen), combined=dict(old+chosen),
                new_queries=len(incoming), old_plus_new_matches=old["tp"]+chosen["tp"],
                counted_new_extra=sum(chosen[k] for k in ("explicit_nonship","unmatched","duplicate")))


def assess(r,data,project,day,pack,locks):
    original,proposals,phys,diagnostics=pack
    origin=r.engine.audit.origin(data,day,original)
    truth=r.engine.audit.references(project,data,day,origin)["full"]
    points=np.vstack((original,*proposals.values()))
    _, ix=np.unique(points[:,1:],axis=0,return_index=True)
    graph=r.engine.scene_for(points[ix],truth,origin)
    base=original[original[:,0]>=r.CUT]
    potential_orig=graph.potential(graph.order[tuple(k)] for k in original[:,1:])
    covered=SHORT.BASE.capacity(graph,original,np.ones(len(original),bool))
    cases={}
    supplemental={}
    for key in ARMS:
        rule=locks[key]
        actual=phys[key]
        fixed=joint_limit(actual if rule is None else actual[actual[:,0]>rule],BUDGET)
        first=joint_limit(actual,BUDGET)
        alternative=joint_limit(phys["ordinary_low"],len(fixed))
        new=proposals[key]
        new_potential=graph.potential(graph.order[tuple(k)] for k in new[:,1:])
        union=np.vstack((original,new))
        new_cap=SHORT.BASE.capacity(graph,union,np.ones(len(union),bool))
        raw_roles=graph.mark(actual)
        alternate_top=joint_limit(phys["ordinary_low"],len(first))
        supplemental[key]=dict(
            native_top24_query_count=len(first),
            same_count_existing_low=relative_summary(graph,base,alternate_top),
            candidate_scores_and_roles=[(row[0],row[1]) for row in raw_roles],
        )
        allowed=0
        for j,(_,k,_,_) in enumerate(raw_roles):
            if sum(row[1] in ("explicit_nonship","unmatched","duplicate") for row in raw_roles[:j+1])>3:
                break
            allowed=j+1
        cases[key]=dict(
            all_sparse_peaks_new_ship_neighbors=int(len(new_potential-potential_orig)),
            all_sparse_peaks_joint_matching_capacity=new_cap,
            july_locked=relative_summary(graph,base,fixed),
            top24=relative_summary(graph,base,first),
            same_count_verified_ordinary_low=relative_summary(graph,base,alternative),
            standalone_first_prefix_under_3_extra={
                "role_counts":dict(Counter(row[1] for row in raw_roles[:allowed])),
                "queries":allowed,
            },
        )
    return dict(ships=len(graph.ship_ids),raw_geometry_capacity=covered,
                diagnostics=diagnostics,cases=cases), supplemental


def execute(project,data,out):
    sys.path[:0]=[str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    early={date:prepare(r,project,data,date) for date in DAYS[:2]}
    locks={k:common_threshold(early,k) for k in ARMS}
    r.engine.save(out/"lock.json",dict(protocol_sha256=SHORT.BASE.digest(HERE/"PROTOCOL_ZH.md"),
        cutoff=locks, measured_calibration={d:x[-1] for d,x in early.items()},
        early_cap=BUDGET, proposed_after_old_pool_radius_m=20*EXCLUSION,
        late_reference_before_freeze=False, formal_confirmation_scored=False))
    print("Locked all methods before late references",flush=True)
    marked={date:assess(r,data,project,date,prepare(r,project,data,date),locks) for date in DAYS[2:]}
    late={day:x[0] for day,x in marked.items()}
    counters={day:x[1] for day,x in marked.items()}
    assert sum(x["ships"] for x in late.values())==165
    assert sum(x["raw_geometry_capacity"] for x in late.values())==153
    assert sum(x["cases"]["power"]["july_locked"]["grounded_old"]["tp"] for x in late.values())==136
    assert sum(x["cases"]["power"]["july_locked"]["grounded_old"].get(k,0) for x in late.values()
               for k in ("explicit_nonship","unmatched","duplicate"))==631
    r.engine.save(out/"results.json",dict(lock_sha256=SHORT.BASE.digest(out/"lock.json"),by_day=late,
                    evaluated_area=3207.8956, formal_confirmation_scored=False))
    pooled={}
    for arm in ARMS:
        rows=sorted([row for case in counters.values() for row in case[arm].pop("candidate_scores_and_roles")],
                    key=lambda point:-point[0])
        tally=Counter()
        best=Counter()
        for i,(score,role) in enumerate(rows):
            tally[role]+=1
            if i+1 < len(rows) and rows[i+1][0]==score:
                continue
            if sum(tally[k] for k in ("explicit_nonship","unmatched","duplicate"))>3:
                break
            best=tally.copy()
        pooled[arm]=dict(whole_two_day_new_list_only=dict(best),
                         reference_true_ships_were_not_removed_by_original_matches=True)
    r.engine.save(out/"supplement.json",dict(same_top24_existing_low_by_date=counters,
                                             pooled_area_3_extra=pooled,
                                             formal_confirmation_scored=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--complete-controls",action="store_true")
    a=p.parse_args()
    if a.verify or a.complete_controls:
        with TemporaryDirectory(prefix="outside_pool_rd_verify_") as f:
            root=Path(f)
            execute(a.project,a.data,root)
            outputs=("lock.json","results.json")
            assert all((HERE/n).read_bytes()==(root/n).read_bytes() for n in outputs)
            if a.complete_controls:
                assert not (HERE/"supplement.json").exists()
                (HERE/"supplement.json").write_bytes((root/"supplement.json").read_bytes())
            else:
                outputs+=("supplement.json",)
                assert (HERE/"supplement.json").read_bytes()==(root/"supplement.json").read_bytes()
        if a.verify:
            (HERE/"verification.json").write_text(json.dumps(
            dict(byte_exact={n:SHORT.BASE.digest(HERE/n) for n in outputs},formal_confirmation_scored=False),
            indent=2)+"\n",encoding="utf-8")
    else:
        assert not (HERE/"lock.json").exists()
        execute(a.project,a.data,HERE)

