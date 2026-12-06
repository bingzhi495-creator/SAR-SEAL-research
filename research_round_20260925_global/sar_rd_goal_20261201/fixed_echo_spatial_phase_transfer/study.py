"""Replay open marine radar echo and test held spatial phase at fixed reference ranges."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import runpy
import sys

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import expit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEEP = ROOT / "deepowt_3244_fixed_native_response"
BORNEO = ROOT / "borneo_fixed_held_phase"
ARMS = ("aligned_phase", "rotated_phase", "magnitude_only")
SEEDS = (11, 29, 47)
UPDATES = 300
FILES = ("lock.json", "results.json")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def phase_readouts(values):
    traces = np.asarray(values, dtype=np.complex128).reshape(-1, 2, 32, 5)
    taper = np.hanning(32)
    taper /= taper.sum()
    means = np.einsum("i,nhic->nhc", taper, traces)
    energy = np.einsum("i,nhic->nh", taper, abs(traces)**2)
    if not np.isfinite(energy).all() or np.any(energy <= 0):
        raise ValueError("Both measured halves need positive finite energy")
    fitting, held = (means / np.sqrt(energy[..., None])).transpose(1, 0, 2)
    term = fitting.conj() * held
    rot = np.exp(2j*np.pi*np.arange(5)/5)
    phase = abs(term.sum(axis=1))
    scrambled = (abs(term @ rot)+abs(term @ rot.conj()))/2
    amplitude = abs(term).sum(axis=1)
    common = np.sqrt((abs(fitting)**2).sum(axis=1)*(abs(held)**2).sum(axis=1))
    return np.column_stack((common, phase, scrambled, amplitude))


def deep_groups(config, burst, events, chunks, excluded):
    by_start = defaultdict(list)
    output = []
    for event in events:
        by_start[event["start"]].append(event)
    for start, items in by_start.items():
        length = items[0]["chirp_length"]
        y, row = divmod(start, burst["cy"])
        t = np.arange(length) / config["fs"]
        p = burst["p"]
        chirp = np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t**2))/np.sqrt(length)
        columns = np.asarray(sorted(x for j, x in chunks if j == y))
        groups = np.split(columns, np.where(np.diff(columns)>1)[0]+1)
        blocks = []
        for part in groups:
            pulses = np.hstack([chunks[y,x][row:row+64] for x in part])
            blocks.append((part[0]*burst["cx"], fftconvolve(pulses, chirp[None, ::-1].conj(),
                                                           axes=1, mode="valid")))
        for event in items:
            ix = event["ranges"]
            controls = [d for d in (-512,-384,-256,-128,128,256,384,512)
                        if all(abs(float(np.median(ix+d-r)))>10 for r in excluded[start])]
            bins = ix[:,None,None] + np.array([0,*controls])[None,:,None] + np.arange(-2,3)[None,None,:]
            floor = np.floor(bins).astype(int)
            mix = bins-floor
            trace = np.zeros(bins.shape, dtype=complex)
            covered = np.zeros(bins.shape, dtype=bool)
            for lo, compressed in blocks:
                seq, win, x = np.nonzero((floor>=lo)&(floor+1<lo+compressed.shape[1]))
                j = floor[seq,win,x]-lo
                a = mix[seq,win,x]
                trace[seq,win,x] = (1-a)*compressed[seq,j] + a*compressed[seq,j+1]
                covered[seq,win,x] = True
            if not covered.all() or len(controls)<2:
                raise ValueError("Fixed ranges and nearby controls must have full support")
            delta = event["distance"]-event["distance"][32]
            phase = np.exp(4j*np.pi*config["freq"]*delta/299792458.)
            output.append(phase_readouts((trace*phase[:,None,None]).transpose(1,0,2)))
    return output


def load_training(cache):
    captured = []

    def measure(*args):
        fresh = deep_groups(*args)
        captured.extend(fresh)
        return {"matched_facility_control_groups":len(fresh)}

    source = runpy.run_path(str(DEEP/"contrast.py"))
    C = source["C"]
    if C != 299792458.:
        raise ValueError("Processing sources have different light-speed constants")
    with patch.dict(source["run"].__globals__, diagnostics=measure):
        run = source["run"](cache,True)
    known = read(DEEP/"result.json")
    for group, case in run["geometry"].items():
        old = known["geometry"][str(group)]
        if case["echo_range_receipts"]!=old["echo_range_receipts"]:
            raise ValueError("Training measurement receipts differ")
    if len(captured)!=15 or run["echo_bytes"]!=7_597_460:
        raise ValueError("Training capture or budget changed")
    return captured, dict(facilities=len(captured), controls=sum(len(g)-1 for g in captured),
                          raw_bytes=run["echo_bytes"], source_receipt_sha256=digest(DEEP/"result.json"))


def fit(groups, index):
    x = np.concatenate([g[:, (0,index)] for g in groups])
    y = np.concatenate([np.arange(len(g))==0 for g in groups]).astype(float)
    w = np.concatenate([np.r_[.5,np.full(len(g)-1,.5/(len(g)-1))] for g in groups])/len(groups)
    mu = w @ x
    sigma = np.sqrt(w @ (x-mu)**2)
    sigma[sigma==0.] = 1.
    inputs = np.column_stack((np.ones(len(x)),(x-mu)/sigma))
    heads=[]
    for seed in SEEDS:
        head = np.random.default_rng(seed).normal(0,.02,3)
        for step in range(UPDATES):
            residual = expit(inputs @ head)-y
            rate = .015 + .185 * (1+np.cos(step*np.pi/(UPDATES-1)))/2
            gradient = inputs.T @ (w*residual) + np.r_[0.,.01*head[1:]]
            head -= rate*gradient
        heads.append(head)

    def predict(group):
        z = np.column_stack((np.ones(len(group)),(group[:,(0,index)]-mu)/sigma))
        return expit(z @ np.asarray(heads).T).mean(axis=1)

    return predict


def threshold(held):
    controls = [(p,1/(len(held)*(len(g)-1))) for g in held for p in g[1:]]
    eligible = []
    for cut in sorted({float(p) for g in held for p in g}, reverse=True):
        known = sum(g[0]>=cut for g in held)
        unknown = sum(weight for p,weight in controls if p>=cut)
        if known and unknown<=.1+1e-13:
            eligible.append((known, -unknown, cut))
    if not eligible:
        return None, 0, 0.
    known, unknown, cut = max(eligible)
    return cut, int(known), float(-unknown)


def load_holdout(ocean):
    # Both published replays use different local modules named probe.
    prior_probe = sys.modules.pop("probe", None)
    try:
        src = runpy.run_path(str(BORNEO/"study.py"))
    finally:
        if prior_probe is not None:
            sys.modules["probe"] = prior_probe
    replay = src["REPLAY"]
    old = src["old"]
    geos, first, band, _, _ = replay["fixed_geometry"](ocean)
    second, _ = replay["candidates"](first, geos, band)
    geos = {g["group"]:g for g in geos}
    expected = read(BORNEO/"lock.json")
    proof = []
    result = {"original_windows":{}, "disjoint_windows":{}}

    def prove(row):
        return old.prove_row(geos[row["g"]],row,band)

    with ThreadPoolExecutor(max_workers=4) as pool:
        ready = list(pool.map(prove, first+second))
    for i,(row,receipt) in enumerate(zip(ready,expected["windows"],strict=True)):
        if (row["g"],row["row"],row["start"])!=(receipt["group"],receipt["row"],receipt["start_pulse_index"]):
            raise ValueError("Held source window differs")
        sizes = {int(k): v[0] for k,v in receipt["expected_chunks"].items()}
        if row["stock"]!=sizes:
            raise ValueError("Held source budget differs")
        source = geos[row["g"]]
        data, receipt = src["raw_range_product"](source,row,
                                                {int(k):v[1] for k,v in receipt["expected_chunks"].items()})
        proof.append(receipt)
        pool = result["original_windows" if i<len(first) else "disjoint_windows"]
        for facility, traces in src["traces"](source,row,data):
            if facility in pool:
                raise ValueError("One facility repeated in the same held window family")
            pool[facility] = phase_readouts(traces[...,old.SEARCH-2:old.SEARCH+3])
    if len(result["original_windows"])!=4 or result["original_windows"].keys()!=result["disjoint_windows"].keys():
        raise ValueError("Expected the same 4 facilities in both separate apertures")
    result = {k:[g[i] for i in sorted(g)] for k,g in result.items()}
    read_bytes = sum(part["bytes"] for group in proof for part in group["objects"])
    if read_bytes!=expected["compressed_echo_bytes"]:
        raise ValueError("Held waveform budget changed")
    return result, dict(facilities=4, control_lines_per_family=8, raw_bytes=read_bytes,
                        source_receipt_sha256=digest(BORNEO/"lock.json"))


def outcomes(rows, heads, lock):
    reports = {}
    for arm in ARMS:
        cut = lock[arm]["threshold"]
        by_family = {k:[heads[arm](g) for g in group] for k,group in rows.items()}
        report = {}
        for family, group in by_family.items():
            ranked = [bool(g[0]>g[1:].max()) for g in group]
            known = [bool(cut is not None and g[0]>=cut) for g in group]
            report[family] = dict(facility_outscores_both_controls=sum(ranked),
                                  facilities_passing_locked=sum(known),
                                  controls_passing_locked=int(sum((g[1:]>=cut).sum() for g in group)) if cut is not None else 0)
        left, right = by_family.values()
        report["both_windows"] = {
            "facility_outscores_both_controls":sum(bool(a[0]>a[1:].max() and b[0]>b[1:].max()) for a,b in zip(left,right,strict=True)),
            "facilities_passing_locked":sum(bool(cut is not None and a[0]>=cut and b[0]>=cut) for a,b in zip(left,right,strict=True)),
        }
        index = ARMS.index(arm)+1
        raw = [sum(bool(g[0,index]>g[1:,index].max()) for g in group) for group in rows.values()]
        report["raw_feature_beats_both_controls_in_each_window_family"] = raw
        reports[arm] = report
    return reports


def run(catalogue,ocean,out):
    training, source = load_training(catalogue)
    locks = {}
    heads = {}
    for j,arm in enumerate(ARMS,1):
        per_group = [fit(training[:i]+training[i+1:],j)(group) for i,group in enumerate(training)]
        cut, hits, accepted = threshold(per_group)
        heads[arm] = fit(training,j)
        locks[arm] = dict(threshold=cut, left_out_turbines_passing=hits, left_out_control_weight_passing=accepted)
    write(out/"lock.json",dict(branches=locks,source=source,seeds=SEEDS,updates_per_fit=UPDATES,
                              features_per_fit=2, folds=len(training), frozen_before_held_echo=True,
                              protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), cutoff_control_budget=.1))
    print("Fixed 3244 calibration on 15 public facilities",locks,flush=True)
    held, proof = load_holdout(ocean)
    baseline = [sum(bool(g[0,0]>g[1:,0].max()) for g in cohort) for cohort in held.values()]
    output = dict(lock_sha256=digest(out/"lock.json"), held_source=proof,
                  branches=outcomes(held,heads,locks), unlearned_common_energy_top_rank_by_window_family=baseline,
                  formal_ship_detection_scored=False, verified_boat_coverage_km2=None)
    write(out/"results.json",output)
    print("3AED held phase",output["branches"],flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalogue",type=Path)
    parser.add_argument("ocean",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if any((HERE/n).is_file()!=args.verify for n in FILES):
        parser.error("Existing summaries should be verified or both should be absent")
    with TemporaryDirectory(prefix="phase_fixed_",dir=HERE) as work:
        out = Path(work)
        run(args.catalogue,args.ocean,out)
        if args.verify:
            for n in FILES:
                if (out/n).read_bytes()!=(HERE/n).read_bytes():
                    raise ValueError(f"Independent replay changed {n}")
            write(HERE/"verification.json",dict(byte_exact={n:digest(HERE/n) for n in FILES}))
        else:
            for n in FILES:
                (out/n).replace(HERE/n)


if __name__=="__main__":
    main()
