"""Direct local range evidence and residual Doppler on fixed native candidate traces."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_nested_rd_rerank"))
from features import calls_for, choose_crops, model, radar

ARMS = ("brightness", "doppler", "joint", "shifted_range", "shifted_frequency")
TAPS = np.arange(-32, 33, 8)
CLOSE = np.arange(3, 6)
FAR = np.array([0, 1, 2, 6, 7, 8])
TAPER = np.hanning(64)
FREQUENCIES = (np.arange(-4, 5)[None, :] + np.array([0, 16])[:, None]) % 64
MAIN = slice(3, 6)


def summarize(traces, taper=TAPER):
    """Return range log contrast and two center-frequency fractions."""
    p = (np.abs(traces) ** 2).mean(axis=-2)
    local, side = p[..., CLOSE].mean(axis=-1), p[..., FAR].mean(axis=-1)
    contrast = np.log10((local + 1e-30) / (side + 1e-30))
    near = traces[..., CLOSE] * taper[..., None]
    fft = np.fft.fft(near, axis=-2)
    power = np.sum(np.abs(fft) ** 2, axis=-1)[..., FREQUENCIES]
    total = power.sum(axis=-1)
    share = power[..., MAIN].sum(axis=-1) / np.maximum(total, 1e-30)
    return np.concatenate((contrast[..., None], share), axis=-1)


def tracks(raw, prm, coords, offsets, readout=summarize, readout_shape=(2, 3), pulse_count=64):
    time_center, row, col = coords.T
    geo = prm[0]
    centers = col[:, None] + np.column_stack((np.zeros(len(col)), offsets))
    target = centers[:, :, None] + TAPS
    half = pulse_count // 2
    times = time_center.astype(int)[:, None] + np.arange(-half, half)
    bins, _, _ = radar.phase_coordinates(prm, times[:, None, :, None], row[:, None, None, None],
                                          target[:, :, None, :])
    valid = np.all((bins >= 0) & (bins < 511), axis=(1, 2, 3))
    valid &= (times[:, 0] >= 0) & (times[:, -1] < len(raw))
    pulse = geo.pulse(row)
    valid &= np.all(geo.valid(pulse[:, None, None], target), axis=(1, 2))
    out = np.zeros((len(coords), *readout_shape))
    if not valid.any():
        return out, valid
    selected = bins[valid]
    time = times[valid, None, :, None]
    left = selected.astype(int)
    frac = selected - left
    sample = raw[time, left] * (1-frac) + raw[time, left+1] * frac
    mid = time_center[valid] - .5
    rel = time - mid[:, None, None, None]
    _, f, chirp = radar.phase_coordinates(prm, mid[:, None, None], row[valid, None, None], target[valid])
    phase = rel * (f[:, :, None, :] + .5 * chirp[:, :, None, :] * rel)
    measurements = readout(sample * np.exp(-2j*np.pi*phase))
    assert np.isfinite(measurements).all()
    out[valid] = measurements
    return out, valid


def make_arms(first, second):
    polar = np.stack((first, second), axis=-1)
    brightness, doppler = polar[:, 0, 0], polar[:, 0, 1]
    shifted_brightness, shifted_doppler = polar[:, 1, 0], polar[:, 0, 2]
    zero = np.zeros_like(brightness)
    groups = ((brightness, zero), (zero, doppler), (brightness, doppler),
              (shifted_brightness, doppler), (brightness, shifted_doppler))
    return np.stack([np.concatenate(v, axis=1) for v in groups], axis=1)


def scan(data, day, folder=HERE, feature_shape=(len(ARMS), 4), readout=summarize,
         readout_shape=(2, 3), combine=make_arms, write_audit=True, pulse_count=64):
    if pulse_count <= 0 or pulse_count % 2:
        raise ValueError("The centered aperture must contain a positive, even pulse count")
    batch_size = max(1, 64 * 64 // pulse_count)
    calls = calls_for(data, day)
    sites, inverse = np.unique(np.vstack([t[:, 1:] for t in calls.values()]).astype(int), axis=0,
                               return_inverse=True)
    files, source = radar.raw_paths(day)
    assignments, geometry = choose_crops(day, sites, files)
    queues = defaultdict(list)
    for i, (key, triple, nominal) in assignments.items():
        queues[key].append((i, triple, nominal))
    design = np.zeros((len(sites), *feature_shape), dtype=np.float32)
    both_valid = np.zeros(len(sites), bool)
    both_nominal = np.zeros(len(sites), bool)
    narrow_valid = np.zeros(len(sites), bool)
    narrow_valid[list(assignments)] = True
    cached = []
    for key, queue in queues.items():
        _, _, vv, vh, _ = files[key]
        channels = [np.load(path, mmap_mode="r", allow_pickle=False) for path in (vv, vh)]
        for start in range(0, len(queue), batch_size):
            indexes, coords, nominal = zip(*queue[start:start+batch_size])
            idx, ps = np.array(indexes), np.array(coords)
            offset = np.where((sites[idx, 0] ^ sites[idx, 1]) & 1, 72, -72)
            rec = [tracks(raw, sensor, ps, offset, readout, readout_shape, pulse_count) for raw, sensor in
                   zip(channels, geometry[key], strict=True)]
            accepted = rec[0][1] & rec[1][1]
            design[idx[accepted]] = combine(rec[0][0], rec[1][0])[accepted]
            both_valid[idx] = accepted
            both_nominal[idx] = accepted & np.asarray(nominal)
            if write_audit and len(cached) < 24 and np.any(accepted):
                pos = np.flatnonzero(accepted)[0]
                cached.append((str(key), ps[pos], int(offset[pos]), design[idx[pos]]))
    assert np.all(both_nominal <= both_valid) and np.all(both_valid <= narrow_valid)
    out, summary = {}, {}
    start = 0
    for scope, rows in calls.items():
        idx = inverse[start:start+len(rows)]
        np.testing.assert_array_equal(sites[idx], rows[:, 1:])
        out[scope+"_calls"] = rows
        out[scope+"_features"] = design[idx]
        out[scope+"_measured"] = both_valid[idx]
        out[scope+"_nominal"] = both_nominal[idx]
        out[scope+"_prior_center"] = narrow_valid[idx]
        summary[scope] = dict(total=len(idx), measured=int(both_valid[idx].sum()),
                              chosen_crop_also_nominal=int(both_nominal[idx].sum()),
                              original_center_crop=int(narrow_valid[idx].sum()))
        start += len(rows)
    cache = data / folder.name
    if write_audit:
        assert cached
        keys, coords, offsets, expected = zip(*cached)
        np.savez_compressed(cache / f"{day}_audit.npz", keys=keys, coords=coords, offsets=offsets,
                            expected=expected)
    np.savez_compressed(cache / f"{day}_features.npz", **out)
    model.prior.HERE = folder
    model.prior.put(f"geometry_{day}.json", dict(source=source, fixed_scopes=summary,
        reference_labels_used=False, range_taps=TAPS.tolist(), offset_abs_bins=72,
        support_rule="both polarizations and both equal-area range stencils using the same source crop",
        named_nominal_rule="joint measurement support intersected with prior 256-pulse nominal center subset"))
    print(day, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("day", choices=("20200724", "20200824", "20200910"))
    args = parser.parse_args()
    (args.data / HERE.name).mkdir(exist_ok=True)
    scan(args.data, args.day)


