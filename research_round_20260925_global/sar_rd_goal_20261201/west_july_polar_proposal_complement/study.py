"""Compare equal-query July proposal complements from archived polarimetric detectors."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0,str(PUBLIC/"west_short_cnn_scene"))
from vh_reader import support_only

DAYS = ("20200719","20200724")
SOURCE = PUBLIC/"dense_polar_channels"
LANES = ("outer","near_old_pool")
ARMS = ("vh_copy","vv_copy","real_single_union","displaced_union")
BUDGETS = (1,3,12)
OFF_GRID = 10.0
CHECK = 32
EXTRAS = ("explicit_nonship","unmatched","duplicate")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path,record):
    path.write_text(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+"\n",
                    encoding="utf8",newline="\n")


def ordered(calls):
    return calls[np.lexsort((calls[:,2],calls[:,1],-calls[:,0]))]


def unique(calls):
    _,indices = np.unique(calls[:,1:],axis=0,return_index=True)
    return calls[np.sort(indices)]


def spread(calls,count):
    """Keep at most count ordered candidates with no pair closer than 200 m."""
    bins = defaultdict(list)
    keep = []
    for i,point in enumerate(calls[:,1:]):
        k,l = np.floor(point/OFF_GRID).astype(int)
        close = [p for a in range(k-1,k+2) for b in range(l-1,l+2) for p in bins[a,b]]
        if close and np.any(np.sum((np.asarray(close)-point)**2,axis=1)<=OFF_GRID**2):
            continue
        keep.append(i)
        bins[k,l].append(point)
        if len(keep)==count:
            break
    return calls[np.asarray(keep,dtype=int)]


def combine(*sources):
    ranks = []
    for calls in sources:
        local = np.array(ordered(calls),dtype=float)
        if len(local):
            local[:,0] = -np.arange(1,len(local)+1)/len(local)
        ranks.append(local)
    return unique(ordered(np.vstack(ranks)))


def prepare(r, project, data, day, high):
    with np.load(r.engine.audit.ordinary(data/SOURCE.name/f"{day}_calls.npz"),allow_pickle=False) as archive:
        rows = {name:archive[name] for name in ("aligned","vh_copy","vv_copy","wrong","wrong_far")}
    baseline = r.engine.original(data,day,"full")
    np.testing.assert_array_equal(rows["aligned"],baseline)
    original_high = baseline[baseline[:,0]>=high]
    old_tree = cKDTree(baseline[:,1:])
    high_tree = cKDTree(original_high[:,1:])
    lanes = {name:{} for name in LANES}
    for name,calls in rows.items():
        if not np.isfinite(calls).all() or not np.array_equal(calls[:,1:],calls[:,1:].astype(int)):
            raise ValueError("Unexpected physical proposal values")
        old_range = old_tree.query(calls[:,1:])[0]
        high_range = high_tree.query(calls[:,1:])[0]
        lanes["outer"][name] = ordered(calls[old_range>OFF_GRID])
        lanes["near_old_pool"][name] = ordered(calls[(old_range<=OFF_GRID)&(high_range>OFF_GRID)])
    for name,bands in lanes.items():
        bands["real_single_union"] = combine(bands["vh_copy"],bands["vv_copy"])
        bands["displaced_union"] = combine(bands["wrong"],bands["wrong_far"])
        if name=="near_old_pool":
            bands["original_low"] = bands["aligned"]
        remove = ("wrong","wrong_far","aligned")
        for n in remove:
            del bands[n]

    queues = {lane:{n:spread(a,CHECK) for n,a in arms.items()} for lane,arms in lanes.items()}
    all_verify = unique(np.vstack([a for group in queues.values() for a in group.values()]))
    eligible = support_only(r,project,data,day,all_verify[:,1:],pulses=64,columns=17)
    good = set(map(tuple,all_verify[eligible,1:]))
    supports = {lane:{n:a[[tuple(q) in good for q in a[:,1:]]] for n,a in arms.items()}
                for lane,arms in queues.items()}
    cap = {lane:min(map(len,group.values())) for lane,group in supports.items()}
    receipt = {lane:dict(full={n:len(a) for n,a in lanes[lane].items()},
                         queried={n:len(a) for n,a in arms.items()},
                         native_supported={n:len(a) for n,a in supports[lane].items()},
                         equal_query={k:min(k,cap[lane]) for k in BUDGETS})
               for lane,arms in queues.items()}
    print(day,receipt,flush=True)
    return baseline,lanes,supports,cap,receipt


def neighbor_slots(graph,calls):
    return [graph.order[tuple(q)] for q in calls[:,1:]]


def new_peak_geometry(graph, baseline, incoming, old_targets):
    full = unique(np.vstack((baseline,incoming)))
    src, dst = [], []
    for i,k in enumerate(neighbor_slots(graph,full)):
        ships = graph.neighbors[k][0]
        src.extend([i]*len(ships))
        dst.extend(ships)
    edges = csr_matrix((np.ones(len(src),dtype=bool),(src,dst)),shape=(len(full),len(graph.events)))
    chosen = maximum_bipartite_matching(edges,perm_type="column")
    scope = graph.potential(neighbor_slots(graph,incoming))
    return dict(maximum_matches=int(np.count_nonzero(chosen>=0)),
                old_unreachable_ships_now_neighboring=len(scope-old_targets))


def append(graph,base,incoming,old_targets):
    pre = graph.mark(base)
    added = np.array(incoming,dtype=float,copy=True)
    if len(added):
        minimum = float(np.min(base[:,0])) if len(base) else 0.
        added[:,0] = minimum-1-np.arange(len(added),dtype=float)/max(1,len(added))
    combined = graph.mark(np.vstack((base,added)))
    if pre!=combined[:len(pre)]:
        raise ValueError("Append altered original ranking or earlier known matches")
    counts = Counter(x[1] for x in combined[len(pre):])
    ship_ids = {x[2] for x in combined[len(pre):] if x[1]=="tp"}
    return dict(added_queries=len(added),added_matches=int(counts["tp"]),
                added_prior_unreachable_matches=len(ship_ids-old_targets),
                added_roles=dict(counts),added_charged=sum(counts[k] for k in EXTRAS))


def evaluate(r, project,data,day,pack,cuts):
    baseline,lanes,supports,cap,_ = pack
    table = unique(np.vstack([baseline,*[a for arms in lanes.values() for a in arms.values()]]))
    refs,grid = r.engine.references(project,data,day)
    graph,_ = r.engine.scene(table,r.engine.sphere(table,grid),refs)
    old_targets = graph.potential(neighbor_slots(graph,baseline))
    baselines = {name:baseline[baseline[:,0]>=cut] for name,cut in cuts.items()}
    basis = {name:dict(Counter(x[1] for x in graph.mark(rows))) for name,rows in baselines.items()}
    by_lane = {}
    for lane,arms in lanes.items():
        by_lane[lane] = {}
        for arm,pool in arms.items():
            qualified = supports[lane][arm]
            by_lane[lane][arm] = dict(
                all_candidates_capacity=new_peak_geometry(graph,baseline,pool,old_targets),
                verified_short_capacity=new_peak_geometry(graph,baseline,qualified,old_targets),
                fixed={b:{name:append(graph,rows,qualified[:min(b,cap[lane])],old_targets)
                          for name,rows in baselines.items()} for b in BUDGETS})
    return dict(known_ships=int(len(graph.ship_ids)),original= basis,
                original_neighboring=len(old_targets),
                original_geometry_capacity=new_peak_geometry(graph,baseline,baseline[:0],old_targets)["maximum_matches"],
                lanes=by_lane)


def pool(result):
    base = {}
    for name in ("raw_high","raw_strict"):
        count = sum((Counter(day["original"][name]) for day in result.values()),Counter())
        base[name] = dict(known_matches=count["tp"],charged=sum(count[k] for k in EXTRAS),roles=dict(count))
    output = {}
    for lane in LANES:
        output[lane] = {}
        for arm in next(iter(result.values()))["lanes"][lane]:
            blocks = [d["lanes"][lane][arm] for d in result.values()]
            fixed = {}
            for b in BUDGETS:
                fixed[b] = {}
                for name,state in base.items():
                    add = [d["fixed"][b][name] for d in blocks]
                    roles = sum((Counter(d["added_roles"]) for d in add),Counter())
                    ships = state["known_matches"]+roles["tp"]
                    extra = state["charged"]+sum(roles[k] for k in EXTRAS)
                    fixed[b][name] = dict(known_matches=ships,charged=extra,added_roles=dict(roles),
                        added_prior_unreachable_matches=sum(d["added_prior_unreachable_matches"] for d in add),
                        added_queries=sum(d["added_queries"] for d in add),joint_target=bool(
                            ships>=71 and extra<=1 and ships>=9*extra))
            output[lane][arm] = dict(fixed=fixed,combined_capacity={
                label:{k:sum(b[label][k] for b in blocks) for k in blocks[0][label]}
                for label in ("all_candidates_capacity","verified_short_capacity")})
    return base,output


def run(project,data,output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/x) for x in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    src = SOURCE/"thresholds.json"
    old = read(src)["locks"]["aligned"]
    cuts = {"raw_high":old["cal_recall80"],"raw_strict":old["cal_strict"]}
    packs = {day:prepare(r,project,data,day,cuts["raw_high"]) for day in DAYS}
    assert sum(len(item[0]) for item in packs.values())==11012
    lock = output/"lock.json"
    write(lock,dict(protocol_sha256=sha(HERE/"PROTOCOL_ZH.md"),published_thresholds_sha256=sha(src),
                    original_cutoffs=cuts,by_day={d:p[-1] for d,p in packs.items()},
                    positional_bound_m=200,checked_native=(64,17),proper_counting_point_count_choices=BUDGETS,
                    run_labels_accessed_before_queue_lock=False,formal_confirmation_scored=False))
    print("All scoped rankings and short support fixed. Scoring historical July references.",flush=True)
    by_date = {d:evaluate(r,project,data,d,pack,cuts) for d,pack in packs.items()}
    known = sum(d["known_ships"] for d in by_date.values())
    base,result = pool(by_date)
    assert known==88
    assert (base["raw_high"]["known_matches"],base["raw_high"]["charged"],
            base["raw_strict"]["known_matches"],base["raw_strict"]["charged"])==(71,316,2,0)
    print("July upper capacity and equal-query increments:",{
        lane:{arm:(row["combined_capacity"]["verified_short_capacity"],
                   [row["fixed"][b]["raw_high"]["added_roles"] for b in BUDGETS])
              for arm,row in arms.items()} for lane,arms in result.items()},flush=True)
    write(output/"results.json",dict(lock_sha256=sha(lock),reference_ships=known,area_km2=1230.6768,
                                    baseline=base,by_date=by_date,pooled=result,
                                    formal_confirmation_scored=False,new_model_training_executed=False))


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("project",type=Path)
    cmd.add_argument("data",type=Path)
    cmd.add_argument("--verify",action="store_true")
    args = cmd.parse_args()
    files = ("lock.json","results.json")
    if any((HERE/f).exists()!=args.verify for f in files):
        raise ValueError("Use --verify to retain the original matched July records")
    with TemporaryDirectory(prefix="west_july_polar_complement_",dir=HERE) as directory:
        scratch = Path(directory)
        run(args.project,args.data,scratch)
        if args.verify:
            for f in files:
                if (HERE/f).read_bytes()!=(scratch/f).read_bytes():
                    raise ValueError(f"Independent run differs in {f}")
            write(HERE/"verification.json",dict(byte_exact={f:sha(HERE/f) for f in files},
                                                 formal_confirmation_scored=False))
        else:
            for f in files:
                (scratch/f).replace(HERE/f)


if __name__=="__main__":
    main()
