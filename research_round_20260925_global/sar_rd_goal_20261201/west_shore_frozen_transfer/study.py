"""Freeze shared candidate score and GSHHG offsets using July only."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import shapely
from shapely.geometry import box
from shapely.ops import transform
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ENVELOPE = PUBLIC/"west_range_mode_locked_envelope"
GEO = PUBLIC/"west_geographic_multiaxis_budget"
sys.path[:0] = [str(ENVELOPE),str(PUBLIC/"west_short_cnn_scene")]
from vh_reader import ground_positions

OFFSETS = (-.5,-.25,0.,.25,.5)
LAND_CLASSES = ("offshore","nearshore","map_land")
ARMS = ("original","inherited","direct_pair","pair_hann","pair_actual_range_mode")
MODES = ("cal_recall80","cal_strict")


def load(name,path):
    spec = spec_from_file_location(name,path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REPLAY = load("shore_frozen_replay",ENVELOPE/"study.py")
write = REPLAY.write
read = REPLAY.read


def shore_classes(project,data,engine,frames):
    shoreline = load("registered_gshhg_source",project/"make_searchable_sea.py")
    layers = {}
    with ZipFile(project/"engineering_local/gshhg-shp-2.3.7.zip") as gshhg:
        for day,frame in frames.items():
            coords,_,_,zone = ground_positions(SimpleNamespace(engine=engine),project,data,
                                                day,frame.raw[:,1:].astype(int))
            to_grid = Transformer.from_crs(4326,32600+zone,always_xy=True)
            from_grid = Transformer.from_crs(32600+zone,4326,always_xy=True)
            region = box(*(coords.min(axis=0)-20_000),*(coords.max(axis=0)+20_000))
            window = box(*transform(from_grid.transform,shapely.segmentize(region,1000)).bounds)
            cut = transform(to_grid.transform,shapely.segmentize(window.boundary,.01))
            if cut.distance(shapely.MultiPoint(coords)) <= 10000:
                raise ValueError("Insufficient continuous shoreline support around selected grid")
            land = shoreline.gshhg_layer(gshhg,"f",1,window)
            land = transform(to_grid.transform,transform(shoreline.TO_DEGREES,land))
            candidates = shapely.points(*coords.T)
            if land.is_empty:
                code = np.zeros(len(coords),dtype=int)
            else:
                distance = shapely.distance(land,candidates)
                if not np.isfinite(distance).all():
                    raise ValueError("Incomplete shoreline classification")
                code = np.where(shapely.covers(land,candidates),2,np.where(distance<=2000,1,0))
            layers[day] = code
            actual = frame.features["actual_range_mode"]
            counts = {name:int((code==i).sum()) for i,name in enumerate(LAND_CLASSES)}
            support = {name:int(((code==i)&np.isfinite(actual[:,-2])).sum())
                       for i,name in enumerate(LAND_CLASSES)}
            print(day,"GSHHG categories",counts,"native extent",support,flush=True)
    return layers


def raw_values(frames,arm):
    if arm in REPLAY.DIRECT:
        return REPLAY.direct_scores(frames,arm)
    pair = REPLAY.direct_scores(frames,"direct_pair")
    source = {"pair_hann":"common_hann","pair_actual_range_mode":"actual_range_mode"}[arm]
    return {day:pair[day]+np.nan_to_num(frame.features[source][:,-2],nan=0.)
            for day,frame in frames.items()}


def scores_at(values,coast,offsets):
    offsets = np.array(offsets)
    return {day:x+offsets[coast[day]] for day,x in values.items()}


def design_groups(arm):
    yield "shared_unadjusted",[(0.,0.,0.)]
    if arm not in ("original","inherited"):
        yield "gshhg_binary",[(0.,a,a) for a in OFFSETS]
        yield "gshhg_three_classes",[(0.,a,b) for a,b in product(OFFSETS,repeat=2)]


def early_cuts(rows, n, area):
    ranked = sorted((entry for day in rows.values() for entry in day),key=lambda row:-row[0])
    scores = np.array([row[0] for row in ranked])
    labels = np.array([row[1] for row in ranked])
    close = np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
    cutoff = scores[close]
    tp = (labels=="tp").cumsum()[close]
    fp = np.isin(labels,("explicit_nonship","unmatched","duplicate")).cumsum()[close]
    high = np.flatnonzero(5*tp>=4*n)
    strict = np.flatnonzero((tp>0)&(tp>=9*fp)&(1000*fp<=area))
    orders = (np.lexsort((-cutoff[high],-tp[high],fp[high])),
              np.lexsort((-cutoff[strict],fp[strict],-tp[strict])))
    return {mode:float(cutoff[ix[order[0]]]) if len(ix) else None
            for mode,ix,order in zip(MODES,(high,strict),orders,strict=True)}


def fit_designs(engine,frames,coast,n,area):
    api = engine.earlier_score
    outputs = {}
    for arm in ARMS:
        values = raw_values(frames,arm)
        outputs[arm] = {}
        cache = {}
        for policy,plans in design_groups(arm):
            best = dict.fromkeys(MODES)
            winners = dict.fromkeys(MODES)
            for offsets in plans:
                if offsets not in cache:
                    row = REPLAY.rank(engine,frames,scores_at(values,coast,offsets))
                    options = early_cuts(row,n,area)
                    cache[offsets] = {m:api.snapshot(row,options[m],n,area) for m in MODES}
                for m,point in cache[offsets].items():
                    if point is None:
                        continue
                    criteria = (point["fp"],-point["tp"]) if m==MODES[0] else (-point["tp"],point["fp"])
                    priority = (*criteria,sum(map(abs,offsets)),offsets)
                    if best[m] is None or priority<best[m]:
                        best[m] = priority
                        winners[m] = dict(offsets=list(offsets),cutoff=point["threshold"],early=point)
            outputs[arm][policy] = winners
            print("July",arm,policy,{m:(d["early"]["tp"],d["early"]["fp"],d["offsets"]) if d else None
                                     for m,d in winners.items()},flush=True)
    return outputs


def coast_summary(frames,coast):
    answer = {}
    for day,code in coast.items():
        frame = frames[day]
        answer[day] = {}
        for i,label in enumerate(LAND_CLASSES):
            take = code==i
            answer[day][label] = dict(candidates=int(take.sum()),candidate_roles=dict(Counter(frame.labels[take])),
                                      native=int((take&np.isfinite(frame.features["actual_range_mode"][:,-2])).sum()))
    return answer


def late_points(engine,frames,coast,designs,n,area):
    api = engine.earlier_score
    results = {}
    for arm,assignment in designs.items():
        values,results[arm] = raw_values(frames,arm),{}
        for policy,targets in assignment.items():
            variants = {}
            for mode,spec in targets.items():
                if spec is None:
                    variants[mode] = None
                    continue
                rank = REPLAY.rank(engine,frames,scores_at(values,coast,spec["offsets"]))
                locked = api.snapshot(rank,spec["cutoff"],n,area)
                prefix = REPLAY.prefix_target(rank,(4*n+4)//5)
                fixed_count = api.snapshot(rank,prefix,n,area)
                variants[mode] = dict(frozen=locked,retrospective_same132=fixed_count)
            results[arm][policy] = variants
            print("Late",arm,policy,{m:(d["frozen"]["tp"],d["frozen"]["fp"],
                                        d["retrospective_same132"]["fp"] if d["retrospective_same132"] else None) if d
                                     else None for m,d in variants.items()},flush=True)
    return results


def run(project,data,work):
    with patch.object(sys,"path",[str(REPLAY.SHARED),*sys.path]):
        common = REPLAY.load("shore_common",REPLAY.SHARED/"study.py")
    gate = read(PUBLIC/"west_chart_nonship_linkage/lock.json")["original_thresholds"]["cal_recall80"]
    lock = work/"lock.json"
    with common.isolated_research_imports(project,PUBLIC):
        early,engine = REPLAY.collect(common,project,data,work,REPLAY.EARLY,lock,gate)
        early_coast = shore_classes(project,data,engine,early)
    n,area = engine.EXPECTED_TRAIN_AND_LOCK
    assert (n,area)==(88,1230.6768)
    assert sum(len(f.raw) for f in early.values())==11012
    designs = fit_designs(engine,early,early_coast,n,area)
    write(lock,dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                    population={"ships":n,"km2":area,"candidates":11012},
                    coastal_support=coast_summary(early,early_coast),designs=designs,
                    late_source_read_before_lock=False,formal_confirmation_scored=False))
    print("Early coastline and score offsets locked before late inputs.",flush=True)
    with common.isolated_research_imports(project,PUBLIC):
        late,engine = REPLAY.collect(common,project,data,work,REPLAY.LATE,lock,gate)
        late_coast = shore_classes(project,data,engine,late)
    area,n = engine.SCOPES["full"]
    assert (n,area)==(165,3207.8956)
    assert sum(len(f.raw) for f in late.values())==30606
    actual = np.bincount(np.concatenate(list(late_coast.values())),minlength=3)
    archived = read(GEO/"results.json")["outcomes"]["original"]["gshhg_three_classes"]["coastal_class_counts"]
    np.testing.assert_array_equal(actual,[archived[str(i)] for i in range(3)])
    write(work/"results.json",dict(lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                                  population={"ships":n,"km2":area,"candidates":30606},
                                  coastal_support=coast_summary(late,late_coast),
                                  late=late_points(engine,late,late_coast,designs,n,area),
                                  late_gshhg_class_counts_exact_archived=True,formal_confirmation_scored=False))


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("project",type=Path)
    cmd.add_argument("data",type=Path)
    cmd.add_argument("--verify",action="store_true")
    args = cmd.parse_args()
    names = ("lock.json","results.json")
    if any((HERE/name).exists()!=args.verify for name in names):
        raise ValueError("Original workpoint receipts already staged")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_coast_frozen_",dir=args.data) as root:
        work = Path(root)
        run(args.project,args.data,work)
        if args.verify:
            digests = {}
            for name in names:
                body = (work/name).read_bytes()
                if (HERE/name).read_bytes()!=body:
                    raise ValueError(f"Changed independent replay: {name}")
                digests[name] = sha256(body).hexdigest()
            write(HERE/"verification.json",dict(byte_exact=digests,formal_confirmation_scored=False))
        else:
            for name in names:
                (work/name).replace(HERE/name)


if __name__=="__main__":
    main()
