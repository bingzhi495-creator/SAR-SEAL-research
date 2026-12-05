"""Test area-normalized alignment of high RD candidate counts across two rings."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
RADII = ((12, 30), (30, 60))
CELL_AREA = .0004
ARMS = ("density_and_norm", "matched_angle", "rotated_angle")
NAMES = ("lock.json", "results.json")


def sector(y, x):
    return np.floor((np.arctan2(y, x)+np.pi/8)/(np.pi/4)).astype(int) % 8


def annuli():
    y, x = np.mgrid[-60:61, -60:61]
    r2, direction = y*y+x*x, sector(y, x)
    return np.array([[(r2 > low*low) & (r2 <= high*high) & (direction == i) for i in range(8)]
                     for low, high in RADII])


def areas(points, domains):
    """Count exact valid 20 m cells by eight sectors using rowwise prefix sums."""
    kernel = annuli()
    intervals = []
    for band in kernel:
        ring = []
        for angular_section in band:
            active = np.pad(angular_section, ((0, 0), (1, 1)))
            begins = np.argwhere(active[:, 1:] & ~active[:, :-1])
            ends = np.argwhere(active[:, :-1] & ~active[:, 1:])
            np.testing.assert_array_equal(begins[:, 0], ends[:, 0])
            ring.append((begins[:, 0]-60, begins[:, 1]-60, ends[:, 1]-60))
        intervals.append(ring)
    groups = defaultdict(list)
    for i, point in enumerate(points):
        groups[tuple((point//512)*512)].append(i)
    result = np.zeros((len(points), 2, 8), dtype=int)
    for (r,c), ids in groups.items():
        mask = np.zeros((632, 632), dtype=bool)
        for top in (r-512, r, r+512):
            for left in (c-512, c, c+512):
                if (top, left) not in domains:
                    continue
                tile = domains[top, left]
                sr, sc = max(top,r-60), max(left,c-60)
                er, ec = min(top+tile.shape[0],r+572), min(left+tile.shape[1],c+572)
                if er > sr and ec > sc:
                    mask[sr-r+60:er-r+60, sc-c+60:ec-c+60] = tile[sr-top:er-top, sc-left:ec-left]
        rows, cols = (points[ids] - (r-60,c-60)).T
        if not mask[rows, cols].all():
            raise ValueError("Candidates must be in their registered observed domain")
        cumulative = np.pad(mask.cumsum(axis=1, dtype=np.int32), ((0,0),(1,0)))
        for j, group in enumerate(intervals):
            for k, (y, lo, hi) in enumerate(group):
                lines = rows[:,None]+y
                result[ids,j,k] = (cumulative[lines,cols[:,None]+hi]-cumulative[lines,cols[:,None]+lo]).sum(axis=1)
        yy, xx = rows[0], cols[0]
        count = (kernel & mask[yy-60:yy+61,xx-60:xx+61]).sum(axis=(2,3))
        np.testing.assert_array_equal(count, result[ids[0]])
    return result


def angular(mark, observed):
    exposure = observed / observed.sum(axis=2, keepdims=True)
    total = mark.sum(axis=2, keepdims=True)
    z = (mark-total*exposure)/np.sqrt((total+2.)*(exposure+.125))
    z -= z.mean(axis=2, keepdims=True)
    length = np.linalg.norm(z, axis=2)
    denominator = length[:,0]*length[:,1]
    same = []
    for rotate in (0,2):
        dot = np.sum(z[:,0]*np.roll(z[:,1], rotate, axis=1), axis=1)
        same.append(np.divide(dot, denominator, out=np.zeros(len(mark)), where=denominator > 1e-10).clip(-1,1))
    return length, *same


def count_high(points, marks):
    if not len(marks):
        return np.zeros((len(points),2,8), dtype=int)
    tree = cKDTree(marks)
    result = np.zeros((len(points),2,8), dtype=int)
    for k, ids in enumerate(tree.query_ball_point(points, 60.)):
        delta = marks[np.asarray(ids,dtype=int)]-points[k]
        r2 = (delta*delta).sum(axis=1)
        direction = sector(delta[:,0],delta[:,1])
        for j,(lo,hi) in enumerate(RADII):
            result[k,j] = np.bincount(direction[(r2>lo*lo) & (r2<=hi*hi)],minlength=8)
    return result


def measure(calls, domains, cutoff):
    points = calls[:,1:].astype(int)
    np.testing.assert_array_equal(points, calls[:,1:])
    observed = areas(points,domains)
    ideal = annuli().sum(axis=(1,2,3))
    covered = observed.sum(axis=2)
    eligible = (covered >= .2*ideal).all(axis=1)
    marks = count_high(points[eligible],points[calls[:,0]>=cutoff-.5])
    assert not np.any((marks > 0) & (observed[eligible] == 0))
    shape, aligned, rotated = angular(marks, observed[eligible])
    density = np.log1p(marks.sum(axis=2)/(covered[eligible]*CELL_AREA))
    values = np.zeros((len(calls),6))
    values[eligible] = np.column_stack((density,shape,aligned,rotated))
    area = sum(x.sum() for x in domains.values())*CELL_AREA
    return values, eligible, dict(candidates=len(calls), qualified=int(eligible.sum()),
                                  area_km2=round(float(area),4), ideal_cells=ideal.tolist(),
                                  candidates_marked=int((calls[:,0]>=cutoff-.5).sum()),
                                  no_direction_within_support=int((shape.prod(axis=1)<=1e-10).sum()))


def input_for(calls, features, cutoff, location, scale):
    base = np.column_stack((np.tanh((calls[:,0]-cutoff)/2.),
                            np.tanh((features[:,:4]-location)/scale)))
    tail = np.column_stack((np.zeros(len(base)), features[:,4:]))
    return {name: np.column_stack((base, v)).astype(np.float32)
            for name,v in zip(ARMS,tail.T,strict=True)}


def fit_ordinary(r, learner, mask, project, data, cutoff):
    scores, known_features, identities, report = [], [], [], {}
    for day in r.wind["EARLY"]:
        bank = r.engine.open_bank(data, project, day, "train")
        held = r.engine.original(data, day, "full")
        if set(map(tuple, bank.calls[:,1:])) & set(map(tuple, held[:,1:])):
            raise ValueError("Training coordinates overlap with calibration")
        values, available, support = measure(bank.calls,mask(data,day,"train"),cutoff)
        ids, labels, _ = r.engine.labelled(data,project,day,bank.calls)
        use = available[ids] & (labels>0)
        approved = ids[use]
        y = labels[use] == 2
        scores.append(bank.calls[approved])
        known_features.append(values[approved])
        identities.append(y)
        report[day] = support | {"fit_ships":int(y.sum()),"fit_nonships":int((~y).sum())}
    calls, x, y = np.vstack(scores), np.vstack(known_features), np.concatenate(identities)
    q1, center, q3 = np.quantile(x[:,:4],[.25,.5,.75],axis=0)
    scale = (q3-q1).clip(min=.125)
    models, fit_log = learner.fit(input_for(calls,x,cutoff,center,scale),calls[:,0]-cutoff,y)
    return models,center,scale,fit_log | dict(by_day=report, checkpoint="final_update",
                                             center=center.tolist(),scale=scale.tolist(),seeds=[11,29,47])


def candidate_frames(r, cfar, learner, mask, models, center, scale, project, data, days, cutoff):
    frames, report = {}, {}
    for day in days:
        calls = r.engine.original(data,day,"full")
        is_early = day in r.wind["EARLY"]
        values, active, items = measure(calls,mask(data,day,"cal" if is_early else "full"),cutoff)
        scores = input_for(calls[active],values[active],cutoff,center,scale)
        diffs = {}
        for name,array in scores.items():
            result = np.zeros(len(calls))
            result[active] = learner.predicted(models[name],array,np.ones(len(array),dtype=bool))[0]
            diffs[name] = result
        graph,_,_ = cfar.attach(r,data,project,day,"full",(calls,calls,None),is_early)
        high = graph.mark(calls[calls[:,0]>=cutoff])
        by_role = {kind: np.array([p[3] for p in high if p[1]==kind and active[p[3]]],dtype=int)
                   for kind in ("tp","explicit_nonship","unmatched","duplicate","ignored")}
        items["role_support_high"] = {kind:len(idx) for kind,idx in by_role.items()}
        pos, neg = by_role["tp"], by_role["explicit_nonship"]
        pair = np.r_[pos,neg]
        if len(pos) and len(neg):
            truth = np.arange(len(pair)) < len(pos)
            items["descriptive_known_high_auc"] = {k:float(roc_auc_score(truth, v))
                                                  for k,v in (("same",values[pair,4]),("rotated",values[pair,5]))}
        report[day] = items
        frames[day] = (graph,calls,diffs)
        print(day, items, flush=True)
    return frames, report


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(project,data,destination):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local","power_rd_projection","local_rd_input","")]
    core = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_original_halfwindow_rerank/study.py")))
    learner = core.load_script("west_rd_signed_union/study.py","angle_budget")
    learner.configure_cpu()
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    mask = runpy.run_path(str(PUBLIC/"within_scene_context/context.py"))["masks"]
    prior = PUBLIC/"west_original_halfwindow_rerank/lock.json"
    anchors = json.loads(prior.read_bytes())["anchors"]
    cutoff = anchors["high"]
    models, center, scale, training = fit_ordinary(r, learner, mask, project, data, cutoff)
    common = (r, cfar, learner, mask, models, center, scale, project, data)
    early, exposure = candidate_frames(*common, r.wind["EARLY"], cutoff)
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    if abs(sum(day["area_km2"] for day in exposure.values())-area) > 1e-6:
        raise ValueError("July observed area differs from the prior pool")
    api = r.engine.earlier_score
    with patch.dict(core.select.__globals__, {"ARMS":ARMS}):
        fixed, choices = core.select(api,r,early,n,area,anchors)
    lock = destination/"lock.json"
    r.engine.save(lock,dict(training=training, early=exposure, early_counts=fixed, arms=choices,
                            anchors=anchors, early_ref_ships=n, early_area_km2=area,
                            protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                            prior_lock_sha256=digest(prior),late_read_before_lock=False,
                            formal_confirmation_scored=False))
    print("July choices locked",digest(lock),flush=True)
    late, exposure = candidate_frames(*common, r.wind["LATE"], cutoff)
    area,n = r.engine.SCOPES["full"]
    if abs(sum(day["area_km2"] for day in exposure.values())-area) > 1e-6:
        raise ValueError("Late observed area differs from the prior pool")
    replay = core.late_report(r,api,cfar,late,n,area,anchors,choices)
    r.engine.save(destination/"results.json",dict(late_area_km2=area,late_refs=n,late=exposure,
                                                   replay=replay,lock_sha256=digest(lock),
                                                   formal_confirmation_scored=False,weights_written=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if not all((HERE/name).exists()==args.verify for name in NAMES):
        raise FileExistsError("Use --verify only with both earlier receipts")
    with TemporaryDirectory(prefix="west_background_direction_",dir=args.data) as temporary:
        path=Path(temporary)
        run(args.project,args.data,path)
        if args.verify:
            for name in NAMES:
                if (path/name).read_bytes() != (HERE/name).read_bytes():
                    raise ValueError(f"Receipt differs on replay: {name}")
            checks={name:digest(HERE/name) for name in NAMES}
            (HERE/"verification.json").write_text(json.dumps(
                dict(byte_exact_sha256=checks,formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")
        else:
            for name in NAMES:
                (path/name).replace(HERE/name)


if __name__ == "__main__":
    main()
