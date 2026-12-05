"""Audit far-range coherent carrier support on ordinary West RD proposals."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC/"west_short_vh_guard_iq_prediction"))
import guard_iq as guard

EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("original", "only_wing_power", "same_carrier", "quarter_turn_control", "wrong_frequency")
FILES = ("lock.json", "results.json")
FFT = 128
HALF = 32
SAMPLES = 2*HALF
WING = 96
INNER = np.arange(-4,5)
CORE = np.arange(-1,2)
COLUMNS = np.r_[CORE, -WING+INNER, WING+INNER]
BANDS = (slice(3,12), slice(12,21))
HANN = np.hanning(HALF)
WRONG = 16
PENALTY = .5
PHASE_MIN = .5
POWER_RATIO = 4.
MIN_TRACKS = 3
MODES = ("high", "strict")
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def write(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                    encoding="utf8", newline="\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def product(u, v):
    denom = np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)
    numerator = (u.conj()*v).sum(axis=1)
    return np.divide(numerator, denom, out=np.zeros_like(numerator), where=denom>0)


def directional(spectrum, first):
    core = spectrum[..., :3]
    anchor = np.argmax((abs(core[:,first])**2).sum(axis=-1), axis=-1)
    rows = np.arange(len(spectrum))
    center = product(core[rows,0,anchor], core[rows,1,anchor])
    unit = np.divide(center.conj(), abs(center), out=np.zeros_like(center), where=abs(center)>0)
    expected = abs(center) >= PHASE_MIN
    powers, real_scores, sham_scores, wrong_powers, wrong_scores = [], [], [], [], []
    for wing in BANDS:
        p = spectrum[...,wing]
        normal = (abs(p)**2).mean(axis=2)
        for displacement, target_power, target_coherence in (
            (0, powers, real_scores), (WRONG, wrong_powers, wrong_scores),
        ):
            k = (anchor+displacement) % FFT
            left, right = p[rows,0,k], p[rows,1,k]
            observed = np.stack((abs(left)**2, abs(right)**2), axis=1)
            passes = (normal > 0) & (observed >= POWER_RATIO*normal)
            target_power.append(passes.sum(axis=-1).min(axis=1))
            fit = product(left, right)*unit
            target_coherence.append(fit.real)
            if not displacement:
                sham_scores.append((1j*fit).real)
    tracks = np.stack(powers, axis=-1).min(axis=-1)
    tracks_wrong = np.stack(wrong_powers, axis=-1).min(axis=-1)
    phase = np.stack(real_scores, axis=-1).min(axis=-1)
    rotated = np.stack(sham_scores, axis=-1).min(axis=-1)
    miss = np.stack(wrong_scores, axis=-1).min(axis=-1)
    power = expected & (tracks >= MIN_TRACKS)
    status = np.column_stack((power, power & (phase >= PHASE_MIN), power & (rotated >= PHASE_MIN),
                              expected & (tracks_wrong >= MIN_TRACKS) & (miss >= PHASE_MIN)))
    values = np.column_stack((abs(center), tracks, phase, rotated, tracks_wrong, miss))
    return status, values


def physical(values):
    halves = values.astype(np.complex128).reshape(-1,2,HALF,len(COLUMNS))
    z = np.fft.fft(halves*HANN[None,None,:,None], n=FFT, axis=2)
    a, ava = directional(z,0)
    b, bva = directional(z,1)
    return np.column_stack((a & b, np.minimum(ava,bva)))


def check():
    pulse = np.arange(SAMPLES)
    base = np.exp(2j*np.pi*11*pulse/FFT)
    tone = np.broadcast_to(base[None,:,None],(1,SAMPLES,len(COLUMNS))).copy()
    np.testing.assert_array_equal(physical(tone)[0,:4],[1,1,0,0])
    np.testing.assert_allclose(physical(tone* (-2+3j)),physical(tone),rtol=1e-14,atol=1e-14)
    wrong = tone.copy()
    wrong[...,3:] *= np.exp(2j*np.pi*WRONG*pulse/FFT)[None,:,None]
    np.testing.assert_array_equal(physical(wrong)[0,:4],[0,0,0,1])
    phase = tone.copy()
    phase[:,HALF:,3:] *= -1j
    np.testing.assert_array_equal(physical(phase)[0,:4],[1,0,1,0])


def measure(r, project, data, day, calls, cut, scope):
    requested = np.flatnonzero(calls[:,0] >= cut-PENALTY)
    xy, lon, lat, zone = guard.ground_positions(r, project, data, day, calls[requested,1:].astype(int))
    out = np.full((len(calls),10), np.nan)
    room_seen = np.full(len(calls), -np.inf)
    near_width = int(np.max(abs(COLUMNS)))
    support = np.zeros((len(calls),3), bool)
    for raw, geo, subids, row, center, col in guard.chip_centers(
            r, guard.BASE.source_dir(project, day), day, xy, lon, lat, zone):
        ids = requested[subids]
        tt = center[:,None]+np.arange(-HALF,HALF)
        cols = col[:,None]+COLUMNS
        central = geo.valid(center,col)
        contained = (central & (tt[:,0]>=0) & (tt[:,-1]<len(raw)) &
                     (cols.min(axis=1)>=0) & (cols.max(axis=1)<raw.shape[1]))
        support[ids[central],0] = True
        support[ids[contained],1] = True
        room = np.minimum.reduce((row,511-row,tt[:,0],len(raw)-1-tt[:,-1],
                                   col-near_width,raw.shape[1]-1-col-near_width))
        admitted = np.flatnonzero(contained & (room > room_seen[ids]))
        for start in range(0,len(admitted),32):
            a = admitted[start:start+32]
            safe = geo.valid(tt[a,:,None],cols[a,None,:]).all(axis=(1,2))
            a = a[safe]
            support[ids[a],2] = True
            raw_part = raw[tt[a,:,None],cols[a,None,:]]
            halves = raw_part.reshape(-1,2,HALF,len(COLUMNS))
            has_signal = np.ones(len(a),bool)
            for tables in (slice(0,3),*BANDS):
                has_signal &= np.any(halves[...,tables]!=0,axis=(2,3)).all(axis=1)
            ok = np.isfinite(raw_part).all(axis=(1,2)) & has_signal
            if ok.any():
                out[ids[a[ok]]] = physical(raw_part[ok])
                room_seen[ids[a[ok]]] = room[a[ok]]
    ready = np.isfinite(out).all(axis=1)
    active = {arm: int(np.count_nonzero(out[:,k]==1.)) for k,arm in enumerate(ARMS[1:])}
    report = dict(candidates=len(calls), requested=len(requested), center=int(support[:,0].sum()),
                  bounds=int(support[:,1].sum()), safe_eligible=int(support[:,2].sum()),
                  fully_measured=int(ready.sum()), in_original_high=int((ready & (calls[:,0]>=cut)).sum()),
                  triggers=active, scope=scope)
    print(day, report, flush=True)
    return out, report


def rerank(r, frames, arm, width, cut=None):
    marked = {}
    for day,(graph,calls,feat) in frames.items():
        a = calls.copy()
        if arm != "original" and width:
            active = feat[:,ARMS.index(arm)-1] == 1.
            a[active,0] -= width
        if cut is not None:
            a = a[a[:,0]>=cut]
        marked[day] = graph.mark(a)
    return marked,r.engine.rank_inputs(marked)


def identities(marked):
    return {day:{row[2] for row in records if row[1] == "tp"} for day,records in marked.items()}


def flags_by_role(frames, cut):
    details = {}
    for day,(graph,calls,values) in frames.items():
        observations = graph.mark(calls)
        roles = {}
        for role in ROLES:
            ix = np.array([row[3] for row in observations if row[0]>=cut and row[1]==role],dtype=int)
            used = ix[np.isfinite(values[ix]).all(axis=1)]
            roles[role] = dict(total=len(ix), common_support=len(used),
                               triggers={arm:int((values[used,k]==1).sum()) for k,arm in enumerate(ARMS[1:])},
                               measurement_medians=np.median(values[used,4:],axis=0).tolist() if len(used) else None)
        details[day] = roles
    return details


def paired_check(frames,cut):
    output = {}
    for day,(graph,calls,values) in frames.items():
        measured = np.isfinite(values).all(axis=1)
        scores = calls[:,0]
        rows = graph.mark(calls)
        good = [a[3] for a in rows if a[0]>=cut and a[1]=="tp" and measured[a[3]]]
        bad = [a[3] for a in rows if a[0]>=cut and a[1]=="explicit_nonship" and measured[a[3]]]
        gaps = abs(scores[good,None]-scores[None,bad])
        ii,jj = linear_sum_assignment(np.where(gaps<=.15,gaps,1000.))
        pairs = [(good[i],bad[j]) for i,j in zip(ii,jj,strict=True) if gaps[i,j]<=.15]
        dif = np.array([values[j,6]-values[i,6] for i,j in pairs])
        output[day] = dict(pairs=len(pairs), nonship_higher_true_phase=int((dif>0).sum()),
                           ship_higher_true_phase=int((dif<0).sum()),
                           median_nonship_minus_ship_true_phase=float(np.median(dif)) if len(dif) else None)
    return output


def run(project,data,output):
    check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    fixed = json.loads((PUBLIC/"west_rd_interpeak_bridge/lock.json").read_bytes())
    cuts = dict(high=r.CUT,strict=fixed["original_strict"])
    api = r.engine.earlier_score

    def read_days(days):
        bank, coverage = {}, {}
        for day in days:
            calls = r.engine.original(data,day,"full")
            z,coverage[day] = measure(r,project,data,day,calls,cuts["high"],"cal" if day in EARLY else "full")
            graph,_,_ = cfar.attach(r,data,project,day,"full",(calls,calls,None),day in EARLY)
            bank[day] = (graph,calls,z)
        return bank,coverage

    early,support = read_days(EARLY)
    n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
    decisions = {}
    for mode,cut in cuts.items():
        decisions[mode] = {}
        old,base = rerank(r,early,"original",0.,cut)
        target = identities(old)
        earlier = api.snapshot(base,cut,n,area)
        for name in ARMS:
            moved,ranked = rerank(r,early,name,PENALTY,cut)
            score = api.snapshot(ranked,cut,n,area)
            new = identities(moved)
            same = all(target[d] <= new[d] for d in target)
            decisions[mode][name] = dict(
                width=PENALTY if same and score["fp"] < earlier["fp"] else 0.,
                fixed=score, retained_all_original_ships=same, baseline=earlier,
            )
    lock = output/"lock.json"
    write(lock,dict(early_support=support, reference_ships=n, area_km2=area, original_cuts=cuts,
                    selections=decisions, protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                    late_data_before_lock=False, formal_confirmation_scored=False))
    print("July lock recorded before late read.",flush=True)
    late,coverage = read_days(LATE)
    area,n = r.engine.SCOPES["full"]
    final = {}
    for arm in ARMS:
        _,score_fixed = rerank(r,late,arm,PENALTY)
        same = cfar.prefix_metrics(score_fixed,ceil(.8*n))[1]
        specs = {}
        for mode,cut in cuts.items():
            _,row = rerank(r,late,arm,decisions[mode][arm]["width"])
            specs[mode] = dict(locked=api.snapshot(row,cut,n,area), fixed=api.snapshot(score_fixed,cut,n,area))
        final[arm] = dict(**specs, same132=api.snapshot(score_fixed,same,n,area))
    baseline = final["original"]
    assert (baseline["high"]["locked"]["tp"],baseline["high"]["locked"]["fp"],
            baseline["strict"]["locked"]["tp"],baseline["strict"]["locked"]["fp"],
            baseline["same132"]["fp"]) == (136,631,5,4,370)
    write(output/"results.json", dict(coverage=coverage, reference_ships=n, area_km2=area,
                    measured_candidate_pool=sum(q["candidates"] for q in coverage.values()),
                    original_high_roles=flags_by_role(late,cuts["high"]),
                    original_strict_roles=flags_by_role(late,cuts["strict"]),
                    matched_known_role_phase=paired_check(late,cuts["high"]),
                    arms=final, lock_sha256=digest(lock),formal_confirmation_scored=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    if not a.verify and any((HERE/f).exists() for f in FILES):
        raise FileExistsError("Original result is kept")
    with TemporaryDirectory(prefix="far_wings_",dir=HERE) as d:
        tmp = Path(d)
        run(a.project,a.data,tmp)
        if a.verify:
            for f in FILES:
                if (tmp/f).read_bytes() != (HERE/f).read_bytes():
                    raise ValueError(f"Independent replay differs in {f}")
            write(HERE/"verification.json",dict(byte_exact={f:digest(HERE/f) for f in FILES},
                                                formal_confirmation_scored=False))
        else:
            for f in FILES:
                (tmp/f).replace(HERE/f)


if __name__ == "__main__":
    main()
