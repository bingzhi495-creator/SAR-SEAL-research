"""Measure both native polarizations on the widest supported central candidate track."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_nested_rd_rerank"))
from features import calls_for, model, physical_locations, radar


DAYS = ("20200724", "20200824", "20200910")
SHORT, LONG = 64, 256
BATCH = 256


def choose_native_crops(day, points, files, *, locate=physical_locations):
    """Prefer a fully measured long window, then use the established crop margin."""
    xy, lon, lat, forward = locate(day, points)
    tree = cKDTree(xy)
    best_width = np.zeros(len(xy), dtype=int)
    best_margin = np.full(len(xy), -np.inf)
    selected, geometry = {}, {}
    for key, (_, n, _, _, xml) in files.items():
        doc = ET.parse(xml).getroot()
        parameters = tuple(radar.sensor_parameters(doc, source, n) for source in radar.SAFE)
        geo = parameters[1][0]
        corners = np.column_stack(forward.transform(geo.longitudes, geo.latitudes))
        midpoint = corners.mean(axis=0)
        close = np.linalg.norm(corners - midpoint, axis=1).max() + 100.
        index = np.asarray(tree.query_ball_point(midpoint, close), dtype=int)
        if not len(index):
            continue
        row, col = radar.inverse_bilinear(geo, lat[index], lon[index])
        margin = np.minimum.reduce((row, col, 511. - row, 511. - col))
        in_crop = margin >= 0.
        index, row, col, margin = index[in_crop], row[in_crop], col[in_crop], margin[in_crop]
        if not len(index):
            continue
        center = np.rint(geo.pulse(row) + .5).astype(int)
        valid, nominal = radar.window_support(parameters, center, row, col, n)
        width = np.where(valid[:, -1], LONG, np.where(valid[:, 0], SHORT, 0))
        win = (width > 0) & ((width > best_width[index]) |
                             ((width == best_width[index]) & (margin > best_margin[index])))
        if not win.any():
            continue
        for k in np.flatnonzero(win):
            selected[index[k]] = (key, (center[k], row[k], col[k]), width[k],
                                   nominal[k, 0], nominal[k, -1])
        best_width[index[win]], best_margin[index[win]] = width[win], margin[win]
        geometry[key] = parameters
    return selected, geometry


def samples_on_track(raw, parameters, coordinates, width):
    center, row, col = coordinates.T
    times = center.astype(int)[:, None] + np.arange(-width // 2, width // 2)
    bins, _, _ = radar.phase_coordinates(parameters, times, row[:, None], col[:, None])
    assert np.all((0 <= bins) & (bins < 511))
    assert np.all((0 <= times) & (times < len(raw)))
    left = np.floor(bins).astype(int)
    frac = bins - left
    interpolated = (1. - frac) * raw[times, left] + frac * raw[times, left + 1]
    mid = center - .5
    _, frequency, slope = radar.phase_coordinates(parameters, mid, row, col)
    delta = times - mid[:, None]
    phase = delta * frequency[:, None] + .5 * slope[:, None] * delta ** 2
    return interpolated * np.exp(-2j * np.pi * phase)


def spectral_features(samples):
    """Nine-frequency-normalized inner-three and center shares, true versus shifted."""
    width = samples.shape[-1]
    assert width in (SHORT, LONG)
    taper = np.hanning(width)
    spec = np.fft.fft(samples * taper / np.linalg.norm(taper), axis=-1)
    index = ((np.arange(-4, 5)[None, :] + np.array([0, 16])[:, None]) * (width // 64)) % width
    power = np.abs(spec[:, index]) ** 2
    energy = power.sum(axis=-1)
    assert np.all(energy > 0) and np.isfinite(energy).all()
    fraction = power / energy[..., None]
    return np.stack((fraction[:, :, 3:6].sum(axis=-1), fraction[:, :, 4]), axis=-1)


def scan(data, day):
    calls = calls_for(data, day)
    sites, inverse = np.unique(np.vstack([rows[:, 1:] for rows in calls.values()]).astype(int),
                               axis=0, return_inverse=True)
    files, source = radar.raw_paths(day)
    chosen, geometry = choose_native_crops(day, sites, files)
    by_chip = defaultdict(list)
    measured, long, nominal64, nominal256 = np.zeros((4, len(sites)), dtype=bool)
    for k, (key, coordinate, width, inside64, inside256) in chosen.items():
        by_chip[key, width].append((k, coordinate))
        measured[k], long[k] = True, width == LONG
        nominal64[k], nominal256[k] = inside64, inside256
    values = np.zeros((len(sites), 2, 4), dtype=np.float32)
    values_long = np.zeros_like(values)
    for (key, width), assignments in by_chip.items():
        _, _, vv, vh, _ = files[key]
        channels = [np.load(f, mmap_mode="r", allow_pickle=False) for f in (vv, vh)]
        for start in range(0, len(assignments), BATCH):
            index, coords = zip(*assignments[start:start+BATCH])
            coords = np.asarray(coords)
            traces = [samples_on_track(raw, prm, coords, width)
                      for raw, prm in zip(channels, geometry[key], strict=True)]
            mid = (width - SHORT) // 2
            values[np.asarray(index)] = np.concatenate(
                [spectral_features(trace[:, mid:mid+SHORT]) for trace in traces], axis=-1)
            if width == LONG:
                values_long[np.asarray(index)] = np.concatenate(
                    [spectral_features(trace) for trace in traces], axis=-1)

    assert len(chosen) == measured.sum()
    assert np.all(nominal256 <= long) and np.all(long <= measured)
    assert np.all(nominal64 <= measured)
    assert np.all((values >= 0) & (values <= 1)) and np.all((values_long >= 0) & (values_long <= 1))
    arrays, receipt = {}, {}
    start = 0
    old_path = data / "west_disjoint_consensus_rank" / f"{day}_features.npz"
    with np.load(old_path, allow_pickle=False) as known:
        for scope, bank in calls.items():
            pos = inverse[start:start+len(bank)]
            start += len(bank)
            np.testing.assert_array_equal(sites[pos], bank[:, 1:])
            prefix = scope + "_"
            np.testing.assert_array_equal(bank, known[prefix+"calls"])
            np.testing.assert_array_equal(long[pos], known[prefix+"measured"])
            np.testing.assert_array_equal(nominal256[pos], known[prefix+"nominal"])
            anchors = pos[long[pos]]
            prior = known[prefix+"features"][long[pos]][:, [0, 1]]
            error_short = float(np.max(abs(values[anchors, 0] - prior[:, 0])))
            error_long = float(np.max(abs(values_long[anchors, 0] - prior[:, 1])))
            assert error_short <= 1e-7 and error_long <= 1e-7
            arrays.update({prefix+"calls": bank, prefix+"features": values[pos],
                           prefix+"features_long": values_long[pos], prefix+"measured": measured[pos],
                           prefix+"long": long[pos], prefix+"nominal": nominal256[pos]})
            receipt[scope] = dict(total=len(bank), real64=int(measured[pos].sum()),
                                  real256=int(long[pos].sum()), nominal64=int(nominal64[pos].sum()),
                                  nominal256=int(nominal256[pos].sum()),
                                  short_only=int((measured[pos] & ~long[pos]).sum()),
                                  no_native_support=int((~measured[pos]).sum()),
                                  prior_long_supported_candidates_checked=len(anchors),
                                  max_true64_difference=error_short, max_true256_difference=error_long)
    np.savez_compressed(data / HERE.name / f"{day}_native.npz", **arrays)
    model.prior.HERE = HERE
    model.prior.put(f"native_support_{day}.json", dict(
        source=source, fixed_scopes=receipt, reference_labels_used=False, widths=[SHORT, LONG],
        features=["vv_inner3", "vv_center", "vh_inner3", "vh_center"],
        frequency_bands=["true", "quarter_prf_shift"],
        domain_rule="prior maximum margin at 256 if available, otherwise maximum margin at 64"))
    print(day, receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("day", choices=DAYS)
    args = parser.parse_args()
    (args.data / HERE.name).mkdir(exist_ok=True)
    scan(args.data, args.day)

