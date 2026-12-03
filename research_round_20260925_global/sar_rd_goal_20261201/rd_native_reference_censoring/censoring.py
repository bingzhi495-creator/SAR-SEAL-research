"""Cross-fit robust reference-track selection on fixed native maritime RD calls."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "rd_native_spectral_filter"
ARMS = ("bright_crosshalf", "shifted_rank", "fixed_inner", "median")
CLOSE = np.arange(3, 6)
FAR = np.array([0, 1, 2, 6, 7, 8])
WINDOW_POWER = np.hanning(32)**2
WINDOW_POWER /= WINDOW_POWER.sum()
EPS = 1e-25


def retained_mean(side, order):
    """Apply ordered exclusion in one measurement half to the opposite half."""
    return np.take_along_axis(side, order[:, ::-1, :4], axis=-1).mean(-1)


def measurements(traces):
    """Return a shared amplitude contrast and four bounded-support readouts."""
    halves = traces.reshape(-1, 2, 2, 32, 9)
    powers = np.sum(np.abs(halves)**2 * WINDOW_POWER[None,None,None,:,None], axis=3)
    same, offset = powers[:, 0], powers[:, 1]
    side = same[...,FAR]
    reference = side.mean(-1)
    center = same[...,CLOSE].mean(-1)
    bright = retained_mean(side, np.argsort(side,axis=-1,kind="stable"))
    shifted = retained_mean(side, np.argsort(offset[...,FAR],axis=-1,kind="stable"))
    inner = side[..., [0,1,4,5]].mean(-1)
    median = np.median(side,axis=-1)
    num = (center,reference,reference,reference,reference)
    den = (reference,bright,shifted,inner,median)
    return np.column_stack([np.log10((a+EPS)/(b+EPS)).mean(-1) for a,b in zip(num,den,strict=True)])


def load_runner():
    spec = importlib.util.spec_from_file_location("ordinary_rd_reference_runner", PARENT/"rd_filter.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    # Keep the shared native sampling, heads and held-out data routing exact.
    runner.ARMS = ARMS
    runner.readout = measurements
    np.testing.assert_array_equal(CLOSE,runner.CLOSE)
    np.testing.assert_array_equal(FAR,runner.FAR)
    return runner


def mark(runner, frames, arm, width):
    out = {}
    for day,(calls,graph,penalties,_) in frames.items():
        corrected = calls.copy()
        corrected[:,0] -= width*penalties[arm]
        out[day] = graph.mark(corrected[corrected[:,0]>=runner.CUT])
    return out


def ship_ids(marked):
    return {(day, identity) for day,matches in marked.items()
            for _,kind,identity,_ in matches if kind=="tp"}


def strict_cut(runner, marked, n, area):
    scored = runner.engine.rank_inputs(marked)
    cut = runner.engine.earlier_score.summarize(scored,n,area)["cal_strict"]
    return runner.engine.earlier_score.snapshot(scored,cut,n,area)


def record(runner, marked, n, area, cut):
    return runner.engine.earlier_score.snapshot(runner.engine.rank_inputs(marked),cut,n,area)


def run(data, project, output):
    r = load_runner()
    e = r.engine
    early = {}
    for day in r.wind["EARLY"]:
        train = day == r.NATIVE
        early[day], y = r.read_day(data,project,day,("train","full") if train else ("full",),train)
        if train:
            models,training = r.fit(early[day]["train"],y)
    calibration = {d:r.candidate_frame(data,project,d,"full",f["full"],models) for d,f in early.items()}
    n,area = e.EXPECTED_TRAIN_AND_LOCK
    base = mark(r,calibration,ARMS[0],0.)
    original = record(r,base,n,area,r.CUT)
    targets = {d:s["tp"] for d,s in original["days"].items()}
    assert list(targets.values()) == [22,49], targets
    lock = {"training":training,"per_date_ship_floor":targets,"early_ship_reference_count":n,
            "early_area_km2":area,"support":{d:v[-1] for d,v in calibration.items()},
            "late_reference_read_before_lock":False,"formal_confirmation_scored":False,
            "original_high":original,"original_strict":strict_cut(r,base,n,area),"tests":{}}
    for method in ARMS:
        trials = []
        for width in r.WIDTHS:
            marked = mark(r,calibration,method,width)
            high = record(r,marked,n,area,r.CUT)
            trials.append((width,high))
        acceptable = [(w,s) for w,s in trials
                      if all(s["days"].get(d,{}).get("tp",0)>=k for d,k in targets.items())]
        width = min(acceptable,key=lambda v:(v[1]["fp"],v[0]))[0]
        lock["tests"][method] = {"width":width,"calibration":trials,
                                 "strict":strict_cut(r,mark(r,calibration,method,width),n,area)}
    lock_path = output/"lock.json"
    e.save(lock_path,lock)
    lock_hash = sha256(lock_path.read_bytes()).hexdigest()
    assert json.loads(lock_path.read_text(encoding="utf-8"))["late_reference_read_before_lock"] is False
    print("July frozen", lock_hash, {k:v["width"] for k,v in lock["tests"].items()},flush=True)

    late = {d:r.read_day(data,project,d,tuple(e.SCOPES))[0] for d in r.wind["LATE"]}
    out = {}
    for scope,(area,n) in e.SCOPES.items():
        frames = {d:r.candidate_frame(data,project,d,scope,v[scope],models) for d,v in late.items()}
        baseline = mark(r,frames,ARMS[0],0.)
        old = ship_ids(baseline)
        out[scope] = {"ship_refs":n,"area_km2":area,"extra_budget":int(area//1000),
                      "paired_support":{d:v[-1] for d,v in frames.items()},
                      "original":record(r,baseline,n,area,r.CUT),
                      "original_july_strict":record(r,baseline,n,area,lock["original_strict"]["threshold"]),
                      "original_retro":e.points(e.rank_inputs(baseline),n,area,e.RETRO),
                      "methods":{}}
        for method,s in lock["tests"].items():
            marked = mark(r,frames,method,s["width"])
            fixed = mark(r,frames,method,.5)
            matches = ship_ids(marked)
            ranks = e.rank_inputs(marked)
            out[scope]["methods"][method] = {
                "width":s["width"],"locked":record(r,marked,n,area,r.CUT),
                "july_strict":record(r,marked,n,area,s["strict"]["threshold"]),
                "matched_ship_turnover":{"lost":len(old-matches),"gained":len(matches-old)},
                "equal_half_width":record(r,fixed,n,area,r.CUT),
                "retro":e.points(ranks,n,area,e.RETRO),
            }
            assert len(matches) == out[scope]["methods"][method]["locked"]["tp"]
        print(scope,{k:(v["locked"]["tp"],v["locked"]["fp"]) for k,v in out[scope]["methods"].items()},flush=True)
    payload = {"lock_sha256":lock_hash,"shared_native_support":True,"new_raw_cache_written":False,
               "formal_confirmation_scored":False,"scopes":out}
    e.save(output/"results.json",payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    args = parser.parse_args()
    sys.path[:0] = [str(args.project/name) for name in ("tools_local","power_rd_projection","")]
    run(args.data,args.project,args.out)
