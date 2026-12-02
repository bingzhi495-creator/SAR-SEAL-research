"""Project all four disjoint received subapertures, then lock scores on common measured water."""
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import os
import sys

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
DATA = PUB.parent / HERE.name
PREVIOUS = PUB.parent / "newark_longer_cpi28"
sys.path.insert(0, str(PUB / "newark_longer_cpi28"))
from source import OLD, START, READ, signals, sample, save
import plane
research = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", "E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
sys.path.insert(0, str(research / "denmark_rd_blind_search"))
from search import ring_sum, score_grid

KINDS = ("rd", "opposite_rd", "frequency_shift_rd")
LOOKS = tuple(f"look{i+1}" for i in range(4))

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def pick(score, core, x, y):
    peaks = core & (score > 0) & (score == maximum_filter(score, 3, mode="constant", cval=-np.inf))
    rr, cc = np.nonzero(peaks)
    xy = np.column_stack((x[peaks], y[peaks]))
    vals = score[peaks]
    tree = cKDTree(xy)
    taken = set()
    kept = []
    for i in np.lexsort((cc, rr, -vals)):
        if i in taken:
            continue
        kept.append(i)
        taken.update(tree.query_ball_point(xy[i], 120))
    return np.column_stack((vals, xy))[kept]

def run():
    DATA.mkdir(exist_ok=True)
    iq, params, meta = signals()
    epoch = datetime.fromisoformat(meta[1].findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
    with np.load(OLD / "plane_cache.npz") as old:
        xyz, focused, active = old["xyz"], old["focused"], old["active"]
        assert float(old["spacing"]) == 24
    raw = {"focused": focused}
    idx = active & np.isfinite(focused) & (focused > 0)
    clocks = {}
    for name, lo, n in [(a, i*64, 64) for i,a in enumerate(LOOKS)] + [("central64",96,64),("parent256",0,256)]:
        p = {k:a[lo:lo+n] for k,a in params.items()}
        t = p["TxTime"]
        clocks[name] = dict(first_index=int(START-96+lo), last_index=int(START-96+lo+n-1),
            first_mid_last_transmit_utc=[(epoch + timedelta(seconds=float(s))).isoformat() for s in (t[0], (t[0]+t[-1])/2,t[-1])],
            span_ms=float((t[-1]-t[0])*1000))
        if name in LOOKS:
            transform = sample.calculate(meta[3], iq[lo:lo+n], p)
            grid = plane.transfer(xyz[idx], p, transform, meta[3])
            for kind in KINDS:
                out = np.full(active.shape, np.nan)
                out[idx] = np.where(grid["valid"],grid[kind],np.nan)
                raw[f"{name}_{kind}"] = out
            clocks[name]["spectrum_shape"] = list(transform["power"].shape)
            del transform, grid
        else:
            with np.load(PREVIOUS / f"n{n}/plane.npz") as prev:
                assert np.array_equal(prev["xyz"],xyz)
                for kind in KINDS:
                    raw[f"{name}_{kind}"] = prev[kind]
    with np.load(PREVIOUS / "n64/water_domain.npz") as domain:
        prior_wet, prior_core = domain["water"],domain["scoreable"]
        x,y = domain["center_x"],domain["center_y"]
    wet = prior_wet & np.logical_and.reduce([np.isfinite(a)&(a>0) for a in raw.values()])
    count = ring_sum(wet.astype("i4"))
    core = wet & (count >= 36)
    scores = {k:score_grid(v,wet,core,count) for k,v in raw.items()}
    assert all(np.all(np.isfinite(s[core])) for s in scores.values())
    for kind in KINDS:
        stack = np.sort([scores[f"{look}_{kind}"][core] for look in LOOKS], axis=0)
        for label, values in [("median4",(stack[1]+stack[2])/2),("second_highest4",stack[2])]:
            z = np.full(core.shape,-np.inf)
            z[core] = values
            scores[f"{label}_{kind}"] = z
    calls, sizes = {}, {}
    for arm, z in scores.items():
        all_calls = pick(z,core,x,y)
        sizes[arm] = len(all_calls)
        for k, selection in [("cap5",all_calls[:5]),("cap20",all_calls[:20]),("z4",all_calls[all_calls[:,0]>=4])]:
            calls[f"{arm}__{k}"] = selection
    np.savez_compressed(DATA / "water_domain.npz",center_x=x,center_y=y,water=wet,scoreable=core)
    np.savez_compressed(DATA / "water_blind.npz",**calls)
    np.savez_compressed(DATA / "scores.npz",**scores)
    np.savez_compressed(DATA / "power.npz",**raw)
    domain_same = np.array_equal(core,prior_core) and np.array_equal(wet,prior_wet)
    base_count = 0
    if domain_same:
        for n, label in [(64,"central64"),(256,"parent256")]:
            with np.load(PREVIOUS/f"n{n}/water_blind.npz") as old:
                for kind in ("focused", *KINDS):
                    for policy in ("cap5","cap20","z4"):
                        a = old[f"{kind}__{policy}"]
                        prefix = kind if kind=="focused" else f"{label}_{kind}"
                        b = calls[f"{prefix}__{policy}"]
                        np.testing.assert_array_equal(a,b)
                        base_count += 1
    save(HERE/"blind.json",dict(windows=clocks,common_water_cells=int(wet.sum()),searchable_cells=int(core.sum()),
         same_as_original_water_and_domain=domain_same,source_grid_spacing_m=24,raw_source_new_bytes=0,
         baseline_arrays_exact=base_count,unsuppressed_rank_list_after_120m=sizes,alarms={k:len(v) for k,v in calls.items()},
         score_file_sha256=digest(DATA/"scores.npz"),alarm_file_sha256=digest(DATA/"water_blind.npz"),domain_file_sha256=digest(DATA/"water_domain.npz")))

if __name__=="__main__":
    run()
