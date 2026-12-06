"""Read actual Doppler trajectories with time-disjoint fit and evaluation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("fixed_bin_crossfit", "linear_crossfit", "permuted_middle", "free_per_quarter")
NAMES = ("lock.json", "results.json")
OFFSETS = np.arange(-12, 13)
INTERCEPT = np.arange(-6, 7)
SLOPES = np.array([0, -1, 1, -2, 2])
COORDS = np.arange(4)
ALL = (INTERCEPT[None, :, None] + SLOPES[:, None, None] * COORDS).reshape(-1,4)
FIXED = ALL[:len(INTERCEPT)]
SCALE = 1e-25


def load(name):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / name)))


def read_bands(cfar,traces):
    _, scale = cfar.reference_mask(traces)
    floor = np.maximum(scale.mean(1,keepdims=True)*1e-12,cfar.POWER_EPS)
    traces = traces/np.maximum(scale,floor)[:,None,:]
    batch, n, width = traces.shape
    power = abs(np.fft.fft(traces*cfar.TAPER,axis=1))**2
    refs = power[:,:,cfar.REF]
    k = int(np.ceil(.75*refs.shape[-1]))-1
    denominator = np.partition(refs,k,axis=2)[:,:,k]
    ratio = cfar.ratio(power[:,:,cfar.CUT],denominator[:,:,None])
    f, c = np.unravel_index(np.argmax(ratio.reshape(batch,-1),axis=1),ratio.shape[1:])
    col = np.flatnonzero(cfar.CUT)[c]
    sub = traces.reshape(batch,4,n//4,width)
    spectrum = abs(np.fft.fft(sub*np.hanning(n//4)[None,None,:,None],n=n,axis=2))**2
    spectrum = (spectrum + np.roll(spectrum,1,axis=2) + np.roll(spectrum,-1,axis=2))/3
    arr = spectrum.transpose(0,2,3,1)
    nrow = np.arange(batch)
    frequencies = (f[:,None]+OFFSETS)%n
    patch = arr[nrow[:,None,None],frequencies[:,:,None],col[:,None,None]+np.arange(-1,2)]
    side = arr[nrow[:,None],frequencies][:,:,cfar.REF]
    contrast = 10*np.log10(np.maximum(patch.mean(2),SCALE)/np.maximum(np.median(side,axis=2),SCALE))
    return contrast.transpose(0,2,1)


def crossfit(values, paths):
    series = values[:, COORDS[None,:], paths + 12]
    used = []
    for fit, test in (((0,2),(1,3)), ((1,3),(0,2))):
        chosen = series[:,:,fit].mean(-1).argmax(1)
        held = series[np.arange(len(values)),chosen][:,test].mean(1)
        used.append(held)
    return np.minimum(*used)


def physical_readout(cfar,traces):
    bands = read_bands(cfar,traces)
    latest = crossfit(bands,ALL)
    shuffled = crossfit(bands[:,(0,2,1,3),:],ALL)
    choice = crossfit(bands,FIXED)
    best = bands.max(2)
    cap = np.minimum(best[:,(0,2)].mean(1),best[:,(1,3)].mean(1))
    if not np.all(latest <= cap+1e-10):
        raise ValueError("The free-peak bound was violated")
    return np.column_stack((choice,latest,shuffled,cap,latest-choice,latest-shuffled))


def summarize(r, cfar, frames, n, area):
    conditional = {}
    pairs = {}
    for j, name in enumerate(ARMS):
        by_day = {}
        for day,(graph, high, z, _) in frames.items():
            keep = np.isfinite(z).all(1)
            rows = high[keep].copy()
            rows[:,0] = z[keep,j]
            by_day[day] = graph.mark(rows)
        rank = r.engine.rank_inputs(by_day)
        ap, cut = cfar.prefix_metrics(rank,99)
        conditional[name] = dict(ap=ap, same99=r.engine.earlier_score.snapshot(rank,cut,n,area))
    for day,(graph, high, z, _) in frames.items():
        old = sorted(graph.mark(high),key=lambda x:x[3])
        assert len(old)==len(high) and np.array_equal([row[0] for row in old],high[:,0])
        y = np.asarray([row[1] for row in old])
        keep = np.isfinite(z).all(1)
        s = np.flatnonzero(keep&(y=="tp"))
        f = np.flatnonzero(keep&(y=="explicit_nonship"))
        cost = abs(high[s,None,0]-high[None,f,0])
        a,b = linear_sum_assignment(np.where(cost<=.10,cost,1e5))
        selected = cost[a,b]<=.10
        a,b = a[selected],b[selected]
        diff = z[s[a]]-z[f[b]]
        pairs[day] = dict(n=len(a), wins=(np.sum(diff>0,axis=0)+.5*np.sum(diff==0,axis=0)).tolist(),
                          median_delta=np.median(diff,axis=0).tolist())
    return conditional, pairs


def run(project,data,folder):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/p) for p in ("tools_local","power_rd_projection","local_rd_input","")]
    ridge = load("west_rd_half_local_ridge_gate/study.py")
    r = load("rd_native_spectral_filter/rd_filter.py")
    cfar = load("west_joshi_rd_cfar_baseline/cfar.py")
    early_before = ridge.read(PUBLIC/"west_rd_half_local_ridge_gate/lock.json")
    late_before = ridge.read(PUBLIC/"west_rd_half_local_ridge_gate/results.json")
    with patch.dict(ridge.measure.__globals__,{"half_contrast":physical_readout,
                    "ARMS":(*ARMS,"vs_fixed")}):
        early, support = ridge.observations(r,cfar,data,project,r.wind["EARLY"])
        assert support==early_before["support"]
        n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
        with patch.dict(ridge.lock_points.__globals__,{"ARMS":ARMS}):
            chosen, old = ridge.lock_points(r,early,n,area)
        lock = folder/"lock.json"
        r.engine.save(lock,dict(choices=chosen,original=old,support=support,
                               protocol_sha256=ridge.digest(HERE/"PROTOCOL_ZH.md"),
                               late_used_for_lock=False))
        print("Four-quarter readout locked.",flush=True)
        late, measured = ridge.observations(r,cfar,data,project,r.wind["LATE"])
    if measured!=late_before["support"]:
        raise ValueError("Compared historical data have different common support")
    base = ridge.marks(late)
    area,n = r.engine.SCOPES["full"]
    original = r.engine.earlier_score.snapshot(r.engine.rank_inputs(base),r.CUT,n,area)
    assert original==late_before["original"]
    frozen = {arm:{k:ridge.compare(r,late,base,j,choices[k]["gate"],n,area)
                    for k in ("identities","counts_only")}
              for j,(arm,choices) in enumerate(chosen.items())}
    conditional,pairs = summarize(r,cfar,late,n,area)
    r.engine.save(folder/"results.json",dict(original=original,frozen=frozen,
                  same_support=conditional,near_score_ship_nonship=pairs, support=measured,
                  descriptors=(*ARMS,"linear_minus_fixed","linear_minus_permuted"),
                  role_distributions=ridge.role_diagnostic(late), lock_sha256=ridge.digest(lock),
                  formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    a = parser.parse_args()
    if any((HERE/n).exists()!=a.verify for n in NAMES):
        raise FileExistsError("Check existing public result files.")
    with TemporaryDirectory(prefix="west_quarter_track_",dir=a.data) as temp:
        out = Path(temp)
        run(a.project,a.data,out)
        if a.verify:
            hashes = {}
            for name in NAMES:
                content = (out/name).read_bytes()
                if content!=(HERE/name).read_bytes():
                    raise ValueError(f"Independent replay changed {name}.")
                hashes[name] = sha256(content).hexdigest()
            (HERE/"verification.json").write_text(json.dumps(
                dict(byte_exact=hashes,formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")
        else:
            for name in NAMES:
                (out/name).replace(HERE/name)


if __name__=="__main__":
    main()
