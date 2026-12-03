"""Compare independent slant-range envelope drift against carrier Doppler in ordinary West VH."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_cross_taper_point_profile"))
from taper_profile import native_api

DAYS = ("20200719", "20200724", "20200824", "20200910")
RANGE = np.arange(-4, 5)
TIME = np.r_[np.arange(-192, -96), np.arange(-48, 48), np.arange(96, 192)]
SHORT_TIME = np.r_[np.arange(-112, -48), np.arange(-32, 32), np.arange(48, 112)]
NFFT = 1024
MIN_SHARE = .15


def center(power):
    floor = np.minimum(power[:, :2].mean(axis=1), power[:, -2:].mean(axis=1))
    weight = np.maximum(power - floor[:, None], 0.)
    return (weight @ RANGE) / np.maximum(weight.sum(axis=1), np.finfo(float).tiny)


def feature(tracks, prf, spacing, wavelength):
    n = len(TIME)//3
    f = np.fft.fftfreq(NFFT)*prf
    middle = tracks[:, n:2*n, 2:7]
    taper = np.hanning(n)[None, :, None]
    ps = (np.abs(np.fft.fft(middle*taper, n=NFFT, axis=1))**2).sum(axis=2)
    search = np.flatnonzero(np.abs(f) <= 400.)
    peak = search[np.argmax(ps[:, search], axis=1)]
    frequency = f[peak]
    share = (ps * (np.abs(f-frequency[:, None]) <= 17.)).sum(axis=1) / ps.sum(axis=1)
    first = center((np.abs(tracks[:, :n])**2).mean(axis=1))
    last = center((np.abs(tracks[:, 2*n:])**2).mean(axis=1))
    elapsed = (TIME[2*n:].mean()-TIME[:n].mean())/prf
    return np.column_stack((frequency, share, last-first,
                           -wavelength*frequency*elapsed/(2*spacing)))


def sample(native, raw, prm, coords):
    geo, prf, spacing, wavelength, _, _ = prm
    c, row, col = coords.T
    times = c.astype(int)[:, None] + TIME
    columns = col[:, None, None] + RANGE[None, None, :]
    ts = times[:, :, None]
    yy = row[:, None, None]
    x, _, _ = native.radar.phase_coordinates(prm, ts, yy, columns)
    middle = c[:, None, None]-.5
    _, f, slope = native.radar.phase_coordinates(prm, middle, yy, columns)
    ok = (np.abs(times-geo.pulse(row)[:, None]).max(axis=1) <= geo.aperture/2)
    ok &= ((times >= 0)&(times < len(raw))).all(axis=1)
    ok &= ((x >= 0)&(x < 511)).all(axis=(1, 2))
    left = np.floor(x[ok]).astype(int)
    tt = ts[ok]
    group = np.flatnonzero(ok)
    measured = geo.valid(tt, left).all(axis=(1, 2)) & geo.valid(tt, left+1).all(axis=(1, 2))
    left, tt, idx = left[measured], tt[measured], group[measured]
    frac = x[idx]-left
    raw_sample = (1-frac)*raw[tt, left] + frac*raw[tt, left+1]
    delta = tt-middle[idx]
    samples = raw_sample * np.exp(-2j*np.pi*(delta*f[idx]+slope[idx]*delta**2/2))
    finite = np.isfinite(samples).all(axis=(1, 2))
    n = len(TIME)//3
    finite &= np.any(np.abs(samples[:, n:2*n, 2:7]) > 0, axis=(1, 2))
    return idx[finite], feature(samples[finite], prf, spacing, wavelength)


def observe(native, day, calls):
    values = np.full((len(calls), 4), np.nan)
    if day == DAYS[0]:
        return values
    files, _ = native.radar.raw_paths(day)
    choices, geometry = native.choose_native_crops(day, calls[:, 1:].astype(int), files)
    grouped = defaultdict(list)
    for i, (name, coords, *_) in choices.items():
        grouped[name].append((i, coords))
    for name, rows in grouped.items():
        _, _, _, path, _ = files[name]
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        prm = geometry[name][1]
        for j in range(0, len(rows), 20):
            ids, coords = zip(*rows[j:j+20])
            kept, out = sample(native, raw, prm, np.asarray(coords))
            values[np.asarray(ids)[kept]] = out
    return values


def movement(values, mask):
    f, share, drift, expected = values.T
    eligible = mask & (share >= MIN_SHARE) & (np.abs(expected) >= .08)
    truth = np.abs(drift[eligible] - expected[eligible])
    reverse = np.abs(drift[eligible] + expected[eligible])
    return {"samples": int(eligible.sum()), "true_lower_error": int(np.sum(truth < reverse)),
            "reverse_lower_error": int(np.sum(reverse < truth)),
            "true_median_absolute_error_bins": float(np.median(truth)) if len(truth) else None,
            "reverse_median_absolute_error_bins": float(np.median(reverse)) if len(reverse) else None,
            "zero_drift_median_absolute_error_bins": float(np.median(np.abs(drift[eligible]))) if len(truth) else None,
            "prediction_magnitude_median_bins": float(np.median(np.abs(expected[eligible]))) if len(truth) else None}


def check_synthetic():
    prf, spacing, wave, f = 1500., 2.33, .0555, 150.
    walk = -wave*f*TIME/(2*prf*spacing)
    x = np.exp(-.5*(RANGE[None, :]-walk[:, None])**2)*np.exp(2j*np.pi*f*TIME[:, None]/prf)
    v = feature(x[None], prf, spacing, wave)[0]
    assert np.sign(v[2]) == np.sign(v[3]) and abs(v[2]-v[3]) < .04
    return v.tolist()


def frame(r, cfar, native, project, data, day):
    full = r.engine.original(data, day, "full")
    high = full[full[:, 0] >= r.CUT]
    values = observe(native, day, high)
    graph, _, _ = cfar.attach(r, data, project, day, "full", (full, high, None), day in DAYS[:2])
    f, share, drift, _ = values.T
    strong = share >= MIN_SHARE
    phase = strong & (np.abs(f) <= 25.)
    joint = phase & (np.abs(drift) <= .20)
    rank = np.flatnonzero(strong)
    equal = np.zeros(len(high), dtype=bool)
    order = np.argsort(np.abs(f[rank]), kind="stable")
    equal[rank[order[:joint.sum()]]] = True
    assert equal.sum() == joint.sum()
    role = np.empty(len(high), dtype=object)
    for row, ((_, label, _, i), x) in enumerate(zip(graph.mark(high), high, strict=True)):
        assert np.array_equal(full[i], x)
        role[row] = label
    finite = np.isfinite(values).all(axis=1)
    support = {
        "candidates_at_preserved_raw_cut": len(high),
        "finite_complete_read": int(finite.sum()), "coherent_share_pass": int(strong.sum()),
        "conditional": {
            label: {"available": int((m & finite).sum()), "source": int(m.sum()),
                    "carrier_motion": movement(values, m)}
            for label in ("all", "tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
            for m in (np.ones(len(role), dtype=bool) if label=="all" else role==label,)
        },
    }
    print(day, support["candidates_at_preserved_raw_cut"], support["finite_complete_read"], flush=True)
    gates = {"original": np.zeros(len(high), bool), "phase_fixed": phase,
             "joint_fixed": joint, "phase_equal_count": equal}
    return {name: graph.mark(high[~flag]) for name,flag in gates.items()}, support


def evaluate(r, rows, totals, area):
    return {
        name: r.engine.earlier_score.snapshot(
            r.engine.rank_inputs({day: x[name] for day, x in rows.items()}),
            r.CUT, totals, area)
        for name in next(iter(rows.values()))
    }


def run(project, data, output, short):
    global TIME
    if short:
        TIME = SHORT_TIME
    prefix = 'short_' if short else ''
    protocol = 'SHORT_PROTOCOL_ZH.md' if short else 'PROTOCOL_ZH.md'
    lock_path = output/f'{prefix}lock.json'
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    native = native_api(project)
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    synthetic = check_synthetic()
    frames, coverage = {}, {}
    for day in DAYS[:2]:
        frames[day], coverage[day] = frame(r, cfar, native, project, data, day)
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    early = evaluate(r, frames, n, area)
    preserved = {arm: {d: q["days"][d]["tp"] == early["original"]["days"][d]["tp"]
                       for d in DAYS[:2]} for arm, q in early.items()}
    lock = {
        "protocol_sha256":sha256((HERE/protocol).read_bytes()).hexdigest(),
        "thresholds": {"fixed_phase_hz":25., "held_drift_bins":.20, "minimum_middle_power_share":MIN_SHARE},
        "baseline_preserve_july":preserved, "arms":early,
        "no_late_read_before_lock":True, "formal_confirmation_scored":False,
    }
    r.engine.save(lock_path, lock)
    late = {}
    for day in DAYS[2:]:
        late[day], coverage[day] = frame(r, cfar, native, project, data, day)
    area, n = r.engine.SCOPES["full"]
    late_result = evaluate(r, late, n, area)
    assert (late_result["original"]["tp"],late_result["original"]["fp"]) == (136,631)
    r.engine.save(output/f"{prefix}results.json",
                  {"coverage":coverage, "late":late_result,
                   "synthetic_frequency_share_drift_predicted":synthetic,
                   "trained":False, "formal_confirmation_scored":False,
                   "lock_sha256":sha256(lock_path.read_bytes()).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    assert not args.output.joinpath("short_lock.json" if args.short else "lock.json").exists()
    run(args.project, args.data, args.output, args.short)

