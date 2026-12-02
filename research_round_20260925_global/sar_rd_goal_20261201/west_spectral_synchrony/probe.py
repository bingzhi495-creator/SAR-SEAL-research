"""Probe simultaneous VV/VH spectral fluctuation on matched known candidates."""

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE_DIR = HERE.parent / "west_copolar_phase_contrast"
sys.path.insert(0, str(PHASE_DIR))
spec = importlib.util.spec_from_file_location("previous_phase_pairs", PHASE_DIR / "experiment.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

from phase_features import model, radar, choose_native_crops, samples_on_track

BINS = np.array([-4, -3, -2, 2, 3, 4])
WIDTH = 64
TOTAL = 256
TAPER = np.hanning(WIDTH)
DIRECT = np.exp(-2j * np.pi * BINS[:, None] * np.arange(WIDTH) / WIDTH)
SCOPES = (("full", "full_supported"), ("sub", "external_supported"))
FIELDS = ("true", "time_shift", "frequency_mirror", "true_minus_shift", "true_minus_mirror")
TOL = 1e-10


def powers(traces):
    """Power-normalize the six outer Doppler bins of each 64-pulse window."""
    windows = traces.reshape(-1, 4, WIDTH) * TAPER
    f = np.fft.fft(windows, axis=-1)[..., BINS]
    p = abs(f)**2
    normalizer = p.sum(axis=-1, keepdims=True)
    assert np.all(normalizer > 0) and np.isfinite(normalizer).all()
    return np.sqrt(p / normalizer)


def cosine(x, y):
    numerator = (x*y).sum(axis=(1, 2))
    denominator = np.sqrt((x*x).sum(axis=(1, 2))*(y*y).sum(axis=(1, 2)))
    assert np.all(denominator > TOL)
    return numerator / denominator


def scores(a, b):
    aa = a - a.mean(axis=1, keepdims=True)
    bb = b - b.mean(axis=1, keepdims=True)
    true = cosine(aa, bb)
    shift = cosine(aa, np.roll(bb, 1, axis=1))
    reflect = cosine(aa, bb[:, :, ::-1])
    values = np.column_stack((true, shift, reflect, true-shift, true-reflect))
    assert np.isfinite(values).all()
    return values


def shared_source_clock(x, y):
    # Align the same discrete 256-pulse interval in the two metadata time bases.
    assert x[1] == y[1] and x[2] == y[2] and x[-1] == y[-1]


def one_geometry(data, day, sets, affine, inverse, cutoff):
    """Prepare identical group rules before computing spectral readouts."""
    raw = {}
    for scope, domain in SCOPES:
        candidates = model.original(day, data, scope)
        labels = model.SCORE.mark(candidates, sets[domain][0], affine, inverse)
        np.testing.assert_array_equal([s for s, _ in labels], candidates[:, 0])
        roles = np.asarray([g for _, g in labels])
        eligible = (candidates[:, 0] >= cutoff) & np.isin(roles, ("tp", "explicit_nonship"))
        raw[scope] = (candidates, roles, eligible)
    pool = np.unique(np.vstack([v[0][v[2], 1:] for v in raw.values()]).astype(int), axis=0)
    lookup = {tuple(x): j for j, x in enumerate(pool)}
    chips, _ = radar.raw_paths(day)
    chosen, geometry = choose_native_crops(day, pool, chips)
    support = np.zeros(len(pool), dtype=bool)
    beams = np.zeros(len(pool), dtype=int)
    for i, (key, _, width, _, _) in chosen.items():
        if width == TOTAL:
            shared_source_clock(*geometry[key])
            support[i] = True
            beams[i] = chips[key][0]

    assignments = {}
    for scope, (rows, roles, eligible) in raw.items():
        sample = rows[eligible]
        types = roles[eligible]
        selection = np.array([lookup[tuple(p)] for p in sample[:, 1:]])
        match = previous.matches(sample, types, support[selection], beams[selection], cutoff)
        assert np.all(np.abs(sample[match[:, 0], 0] - sample[match[:, 1], 0]) <= previous.CALIPER)
        assignments[scope] = (sample, types, selection, match, len(rows))
    return chips, chosen, geometry, support, beams, assignments


def measure(chips, chosen, geometry, assignments):
    groups = defaultdict(list)
    wanted = set()
    for _, _, selection, match, _ in assignments.values():
        wanted.update(selection[match].ravel())
    for index in sorted(wanted):
        chip = chosen[index][0]
        groups[chip].append(index)
    spectral_scores = {}
    independent_error = 0.
    independent_count = 0
    for chip, indexes in groups.items():
        paths = chips[chip][2:4]
        coords = np.array([chosen[ii][1] for ii in indexes])
        paths = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
        data = [samples_on_track(raw, prm, coords, TOTAL)
                for raw, prm in zip(paths, geometry[chip], strict=True)]
        a, b = (powers(x) for x in data)
        if independent_count < 16:
            # Explicit matrix DFT is applied independently of np.fft.fft.
            for trace, observed in zip(data, (a, b), strict=True):
                d = abs((trace[0].reshape(4, WIDTH)*TAPER) @ DIRECT.T)**2
                expected = np.sqrt(d / d.sum(axis=-1, keepdims=True))
                independent_error = max(independent_error, float(np.max(abs(expected-observed[0]))))
                independent_count += expected.size
        spectral_scores.update(zip(indexes, scores(a, b), strict=True))
    assert independent_error < 1e-10
    return spectral_scores, independent_count, independent_error


def summary(x):
    x = np.asarray(x)
    return dict(size=len(x), higher=int((x > TOL).sum()), ties=int((abs(x) <= TOL).sum()),
                median=float(np.median(x)) if len(x) else None)


def run(data):
    model.SCORE.scan.geolibs()
    base = HERE.parent / "dense_polar_channels" / "thresholds.json"
    cutoff = model.prior.get(base)["locks"]["aligned"]["cal_recall80"]
    days = {}
    for day in model.prior.LATER:
        sets, affine, inverse = model.SCORE.reference_sets(day, data)
        chips, chosen, geometry, support, beams, pairs = one_geometry(data, day, sets, affine, inverse, cutoff)
        measured, independent_count, independent_error = measure(chips, chosen, geometry, pairs)
        report = {}
        for scope, (rows, roles, selection, match, candidate_count) in pairs.items():
            paired_sites = selection[match]
            recorded = np.array([measured[p] for p in paired_sites.ravel()]).reshape(-1, 2, len(FIELDS))
            deltas = recorded[:, 0] - recorded[:, 1]
            report[scope] = dict(fixed_candidates=candidate_count, known_above_cutoff=dict(Counter(roles)),
                eligible_256=dict(Counter(roles[support[selection]])), pairs=len(match),
                pairs_by_swath=dict(Counter(str(k) for k in beams[paired_sites[:, 0]])),
                original_absolute_score_difference=summary(abs(rows[match[:, 0], 0] - rows[match[:, 1], 0])),
                metrics_ship_minus_nonship={k: summary(value) for k,value in zip(FIELDS,deltas.T,strict=True)})
        days[day] = dict(scopes=report, independent_dft_values=independent_count,
                         maximum_independent_dft_difference=independent_error)
    output = dict(original_cutoff=cutoff, max_baseline_score_gap=previous.CALIPER,
                  windows=4, measured_pulses_in_window=WIDTH, bin_offsets=BINS.tolist(),
                  real_polarization_time_lag_control_windows=1,
                  fixed_one_to_one_selection_before_spectral_scoring=True, by_day=days)
    (HERE / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
