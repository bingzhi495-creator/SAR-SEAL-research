"""Measure phase agreement between paired, time-aligned native VV/VH traces."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"west_complete_rd_fallback"))
from extract_native import calls_for, choose_native_crops, model, radar, samples_on_track, DAYS

ARMS = ("amplitude", "phase", "shift_phase")
SHORT = 64
SHIFT = 17
EPS = 1.e-30


def coherence(a, b):
    value = np.sum(a * b.conj(), axis=-1)
    magnitude = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.abs(value) / np.maximum(magnitude, EPS)


def phase_values(a, shifted_b, w):
    joint = a * shifted_b.conj()
    local = (joint*w).reshape(-1, 4, 16).sum(axis=2)
    strength = w.reshape(-1, 4, 16).sum(axis=2)
    return np.column_stack((np.abs(joint.mean(axis=1)),
        np.abs((joint*w).sum(axis=1))/np.maximum(w.sum(axis=1), EPS),
        (np.abs(local)/np.maximum(strength, EPS)).mean(axis=1),
        np.abs((joint[:, 1:]*joint[:, :-1].conj()).mean(axis=1))))


def summaries(a, b):
    a_abs, b_abs = np.abs(a), np.abs(b)
    a_unit = a / np.maximum(a_abs, EPS)
    b_unit = b / np.maximum(b_abs, EPS)
    w = a_abs * b_abs
    z, t = a_abs - a_abs.mean(axis=1, keepdims=True), b_abs - b_abs.mean(axis=1, keepdims=True)
    cov = np.sum(z*t, axis=1) / np.maximum(np.linalg.norm(z, axis=1)*np.linalg.norm(t, axis=1), EPS)
    spectrum = np.column_stack((coherence(a_abs, b_abs), cov,
        coherence(a_abs.reshape(-1, 4, 16).mean(axis=2), b_abs.reshape(-1,4,16).mean(axis=2)),
        coherence(np.diff(a_abs, axis=1), np.diff(b_abs, axis=1))))
    return np.stack((spectrum, phase_values(a_unit, b_unit, w),
                     phase_values(a_unit, np.roll(b_unit, SHIFT, axis=1), w)), axis=1)


def same_clock(a, b):
    prf, prf_other = a[1], b[1]
    interval_difference = abs(1/prf - 1/prf_other)
    time_ticks = abs(a[-1]-b[-1]) * prf
    lag_64 = interval_difference * (SHORT - 1) * prf
    range_difference = abs(a[2]-b[2])/max(a[2],b[2])
    return time_ticks, lag_64, range_difference


def scan(data, day):
    bank = calls_for(data, day)
    sites, inverse = np.unique(np.vstack([r[:, 1:] for r in bank.values()]).astype(int),
                               axis=0, return_inverse=True)
    sources, inventory = radar.raw_paths(day)
    assignment, geometry = choose_native_crops(day, sites, sources)
    groups = defaultdict(list)
    result = np.zeros((len(sites), 3, 4), "f4")
    measured, nominal = np.zeros((2, len(sites)), bool)
    beam = np.zeros(len(sites), dtype=np.uint8)
    clocks = {key: same_clock(*geometry[key]) for key, _, _, _, _ in assignment.values()}
    align_ok = {key for key,(time,diff,dx) in clocks.items() if time+diff <= .05 and dx <= 1e-6}
    for i,(key, pts, _, is_nominal, _) in assignment.items():
        if key in align_ok:
            groups[key].append((i, pts, is_nominal))
    for key, points in groups.items():
        swath, _, vv, vh, _ = sources[key]
        both = [np.load(p, allow_pickle=False, mmap_mode="r") for p in (vv, vh)]
        for start in range(0, len(points), 128):
            inds, coordinates, valid = zip(*points[start:start+128])
            ix, crd = np.asarray(inds), np.asarray(coordinates)
            a,b = [samples_on_track(p, prm, crd, SHORT)
                   for p,prm in zip(both, geometry[key], strict=True)]
            result[ix] = summaries(a,b)
            measured[ix], nominal[ix], beam[ix] = True, valid, swath
    assert np.isfinite(result).all() and np.all(abs(result) <= 1.000001)
    cache = {}
    scope_report = {}
    start = 0
    for scope, rows in bank.items():
        ix = inverse[start:start+len(rows)]
        np.testing.assert_array_equal(rows[:,1:], sites[ix])
        cache[scope+"_calls"] = rows
        cache[scope+"_features"] = result[ix]
        cache[scope+"_measured"] = measured[ix]
        cache[scope+"_nominal"] = nominal[ix]
        cache[scope+"_beam"] = beam[ix]
        scope_report[scope] = dict(total=len(rows), measured=int(measured[ix].sum()),
                                  measured_within_nominal_64=int(nominal[ix].sum()))
        start += len(rows)
    receipt = dict(aperture=SHORT, incorrect_phase_offset_samples=SHIFT,
        shared_center_geometry=True, maximum_allowed_source_clock_shift_ticks=.05,
        selected_crop_clock_maxima=np.max(np.stack(tuple(clocks.values())), axis=0).tolist(),
        maximum_clock_columns=["first_timestamp_difference_ticks","extra_separation_64_ticks","relative_range_spacing"],
        selected_crops_clock_checked=len(clocks), cropped_sources_clock_passed=len(align_ok),
        found_before_clock_screen=len(assignment), raw_inventory=inventory, fixed_scopes=scope_report)
    np.savez_compressed(data/HERE.name/f"{day}_features.npz", **cache)
    model.prior.HERE = HERE
    model.prior.put(f"geometry_{day}.json", receipt)
    print(day, scope_report, receipt["selected_crop_clock_maxima"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("day", choices=DAYS)
    args = parser.parse_args()
    (args.data/HERE.name).mkdir(exist_ok=True)
    scan(args.data, args.day)

