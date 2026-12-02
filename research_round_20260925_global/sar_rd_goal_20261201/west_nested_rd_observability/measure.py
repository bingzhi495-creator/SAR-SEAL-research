"""Support and matched reference measurements for nested native maritime RD windows."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "azimuth_spectrum_observability"),
                str(PUBLIC / "matched_complex_observations")]
from compare_population import matching
from sample import refs, common, scan, inverse_bilinear
from blind import DAYS, ROOT, SAFE, PATTERN, read, prepare_path, sensor_parameters
sys.path.insert(0, str(PUBLIC / "dense_identity_heads"))
from identity_data import split, adapt

WIDTHS = (64, 128, 256)
POL = ("vv", "vh")
CHOICES = ("real64", "real128", "real256", "zero_pad64", "offset64", "offset128", "offset256")


def raw_paths(day):
    files, folder = prepare_path(day)
    shapes = read(folder / "native_shapes.json")
    result = {}
    counts = Counter()
    for path in files:
        meta = PATTERN.fullmatch(path.name)
        key, beam = meta[7], int(meta[6])
        vv = ROOT / "later_polar_transfer" / "private" / day / "native_vv" / f"{key}.npy"
        a, b = (np.load(f, mmap_mode="r", allow_pickle=False) for f in (vv, path))
        n = len(a)
        assert a.shape == b.shape == tuple(shapes[key]) == (n, 512)
        assert a.dtype == b.dtype == np.complex64 and n >= 256
        counts[n] += 1
        result[key] = (beam, n, vv, path, path.with_name(f"DB_OPENSAR_VD_{key}.xml"))
    return result, dict(chips=len(result), paired_complex_header_rows_min=min(counts),
                        paired_complex_header_rows_max=max(counts),
                        chips_with_at_least_512=sum(v for n, v in counts.items() if n >= 512))


def water(data, day):
    src = data / "dense_polar_channels" / day
    files = sorted(read(src / "grid.json")["files"])
    pieces = []
    for name in files:
        with np.load(src / name, allow_pickle=False) as z:
            r, c = z["offset"]
            dy, dx, h, w = z["core"]
            domain = z["domain"][dy:dy+h, dx:dx+w]
        pieces.append((int(r+dy), int(c+dx), w, np.flatnonzero(domain)))
    total = sum(len(v) for _, _, _, v in pieces)
    rng = np.random.default_rng([20261203, 912, int(day)])
    positions = np.sort(rng.choice(total, min(4096, total), replace=False))
    rows = []
    count = 0
    for r, c, w, choices in pieces:
        subset = positions[(positions >= count) & (positions < count + len(choices))] - count
        index = choices[subset]
        rows.extend(zip(r + index // w, c + index % w))
        count += len(choices)
    return np.asarray(rows), total


def coordinates(data, day):
    references, forward = refs(day, data)
    if day == DAYS[0]:
        _, _, _, _, _, grid, _, _forward, inverse = scan.geometry(day)
    else:
        _, _, _, _, grid, _, _, inverse = common(day)
    aff = grid * scan.geolibs()[0].scale(2)
    if day == DAYS[0]:
        filtered = []
        for point in references:
            c, r = np.floor((~aff) * (point["x"], point["y"])).astype(int)
            if split(day, r, c) == "train" and adapt.inside(r, c):
                filtered.append(point)
        references = filtered
    xy = np.array([(w["x"], w["y"]) for w in references])
    groups = dict(references=len(xy))
    total = None
    if day != DAYS[0]:
        # Candidate order and bank remain fixed. No late reference is used for the probes.
        with np.load(data / "dense_identity_heads" / f"{day}_calls.npz", allow_pickle=False) as z:
            original = z["ordinary"][:, 1:].astype(int)
        sample, total = water(data, day)
        for name, rows in (("ordinary_candidates", original), ("uniform_actual_sea", sample)):
            px, py = aff * (rows[:, 1] + .5, rows[:, 0] + .5)
            xy = np.vstack([xy, np.column_stack((px, py))])
            groups[name] = len(rows)
    lon, lat = inverse.transform(*xy.T)
    return references, groups, total, xy, lat, lon, forward


def phase_coordinates(prm, time, row, col):
    geo, prf, spacing, wavelength, rates, first = prm
    rate = np.interp(col, np.arange(len(rates)), rates)
    dt = first + np.asarray(time) / prf - (geo.burst_row + row) * geo.line_interval
    return col - wavelength * rate * dt ** 2 / (4 * spacing), dt * rate / prf, rate / prf ** 2


def window_support(both, center, rr, cc, n):
    measured, nominal = [], []
    for width in WIDTHS:
        t1, t2 = center - width // 2, center + width // 2 - 1
        found = (t1 >= 0) & (t2 < n)
        in_nominal = np.ones(len(center), dtype=bool)
        for prm in both:
            geo, prf, spacing, wave, rates, first = prm
            pulse = geo.pulse(rr)
            found &= geo.valid(pulse, cc)
            x1, _, _ = phase_coordinates(prm, t1, rr, cc)
            x2, _, _ = phase_coordinates(prm, t2, rr, cc)
            vertex = ((geo.burst_row + rr) * geo.line_interval - first) * prf
            xv = np.where((vertex >= t1) & (vertex <= t2), cc, x1)
            found &= (np.minimum.reduce((x1, x2, xv)) >= 0) & (np.maximum.reduce((x1, x2, xv)) < 511)
            in_nominal &= np.maximum(abs(t1 - pulse), abs(t2 - pulse)) <= geo.aperture / 2
        measured.append(found)
        nominal.append(found & in_nominal)
    support = np.stack(measured, axis=1)
    strict = np.stack(nominal, axis=1)
    assert np.all(support[:, :-1] >= support[:, 1:])
    return support, strict


def choose(data, day, files):
    refs_here, groups, cells, xy, lat, lon, forward = coordinates(data, day)
    tree = cKDTree(xy)
    all_measured = np.zeros((len(xy), 3), bool)
    all_nominal = np.zeros_like(all_measured)
    best = np.full(len(refs_here), -np.inf)
    assignments = {}
    prepared = {}
    for key, (beam, n, vv, vh, meta) in files.items():
        doc = ET.parse(meta).getroot()
        ps = tuple(sensor_parameters(doc, s, n) for s in SAFE)
        geo = ps[1][0]
        corners = np.column_stack(forward.transform(geo.longitudes, geo.latitudes))
        mid = corners.mean(axis=0)
        ids = np.array(tree.query_ball_point(mid, np.linalg.norm(corners - mid, axis=1).max() + 100.),
                       dtype=int)
        if not len(ids):
            continue
        row, col = inverse_bilinear(geo, lat[ids], lon[ids])
        margin = np.minimum.reduce((row, col, 511-row, 511-col))
        choose_here = margin >= 0
        if not choose_here.any():
            continue
        idx = ids[choose_here]
        rr, cc, m = row[choose_here], col[choose_here], margin[choose_here]
        center = np.rint(geo.pulse(rr) + .5).astype(int)
        found, nominal = window_support(ps, center, rr, cc, n)
        all_measured[idx] |= found
        all_nominal[idx] |= nominal
        for pos in np.flatnonzero(found[:, -1] & (idx < len(refs_here))):
            k = idx[pos]
            if m[pos] > best[k]:
                assignments[k] = (key, center[pos], rr[pos], cc[pos], bool(nominal[pos, -1]))
                best[k] = m[pos]
                prepared[key] = (ps, beam)
    ledger = {}
    start = 0
    for name, n in groups.items():
        part = slice(start, start+n)
        ledger[name] = dict(total=n, complete_measured_windows={str(k): int(v) for k, v in
                            zip(WIDTHS, all_measured[part].sum(axis=0))},
                            also_within_nominal_aperture={str(k): int(v) for k, v in
                            zip(WIDTHS, all_nominal[part].sum(axis=0))})
        if name == "uniform_actual_sea":
            ledger[name]["all_original_measured_area_km2"] = cells * .0004
        start += n
    return refs_here, assignments, prepared, ledger


def concentration(samples, fft_n, shift=0):
    taper = np.hanning(len(samples))
    x = samples * taper / np.linalg.norm(taper)
    spectrum = np.fft.fft(x, n=fft_n)
    index = (np.arange(-4, 5) + shift) * (fft_n // 64)
    power = abs(spectrum[index % fft_n]) ** 2
    share = power / power.sum()
    return np.array([1. + xlogy(share, share).sum() / np.log(9.), share[4]])


def measure(raw, prm, center, row, col):
    times = np.arange(center - 128, center + 128)
    bins, _, _ = phase_coordinates(prm, times, row, col)
    low = bins.astype(int)
    value = raw[times, low] * (1. + low - bins) + raw[times, low+1] * (bins - low)
    mid = center - .5
    _, f, chirp = phase_coordinates(prm, mid, row, col)
    rel = times - mid
    corrected = value * np.exp(-2j * np.pi * (rel * f + .5 * chirp * rel**2))
    bands = {}
    for n in WIDTHS:
        start = (256 - n) // 2
        wave = corrected[start:start+n]
        bands["real"+str(n)] = concentration(wave, n)
        bands["offset"+str(n)] = concentration(wave, n, shift=16)
        if n == 64:
            bands["zero_pad64"] = concentration(wave, 256)
            p = np.mean(abs(wave) ** 2)
    assert p > 0 and all(np.isfinite(bands[k]).all() for k in CHOICES)
    return bands, 10. * np.log10(p)


def outcomes(pair):
    if not pair:
        return dict(pairs=0)
    real_deltas = {}
    for name in CHOICES:
        for k, feature in enumerate(("concentration", "center_share")):
            per = np.stack([u["values"][name][:, k] - v["values"][name][:, k] for u, v in pair])
            real_deltas[name, feature] = np.column_stack((per, per.mean(axis=1)))
    for name in ("real128", "real256", "offset128", "offset256"):
        base = "real64" if name.startswith("real") else "offset64"
        for feature in ("concentration", "center_share"):
            real_deltas[name+"_gain", feature] = real_deltas[name, feature] - real_deltas[base, feature]
    return dict(pairs=len(pair), readouts={n+"_"+m: dict(median=np.median(a, axis=0).tolist(),
                     ship_higher=(a > 0).sum(axis=0).tolist(), ties=(a == 0).sum(axis=0).tolist())
                           for (n, m), a in real_deltas.items()}, axis=list(POL)+["mean"])


def day_run(data, day):
    files, stock = raw_paths(day)
    rows, assignments, prepared, coverage = choose(data, day, files)
    per_chip = defaultdict(list)
    for i, (key, center, row, col, nominal) in assignments.items():
        per_chip[key].append((i, (center, row, col), nominal))
    max_pad_diff = 0.
    for key, points in per_chip.items():
        beam, n, vv, vh, _ = files[key]
        both = [np.load(path, mmap_mode="r", allow_pickle=False) for path in (vv, vh)]
        prm, old_beam = prepared[key]
        assert beam == old_beam
        for i, coord, nominal in points:
            records, power = zip(*(measure(a, g, *coord) for a, g in zip(both, prm, strict=True)))
            values = {k: np.stack([r[k] for r in records]) for k in CHOICES}
            max_pad_diff = max(max_pad_diff, float(np.max(abs(values["real64"] - values["zero_pad64"]))))
            rows[i].update(status="measured", swath=beam, power=float(power[1]), values=values,
                           nominal=nominal)
    assert max_pad_diff < 1e-12
    scopes = {}
    for scope in sorted({p["scope"] for p in rows}):
        subset = [p for p in rows if p["scope"] == scope]
        pair, graph = matching(subset, "ship", "nonship", size=True)
        nominal_pairs = [(u, v) for u, v in pair if u["nominal"] and v["nominal"]]
        scopes[scope] = dict(references=Counter(r["role"] for r in subset),
                             measured=Counter(r["role"] for r in subset if r["status"] == "measured"),
                             match_options=graph, paired=outcomes(pair),
                             fixed_pairs_inside_both_nominal_apertures=outcomes(nominal_pairs))
    return dict(source=stock, geometry=coverage, scopes=scopes,
                max_same_frequency_zero_padding_difference=max_pad_diff)


def run(data):
    result = {}
    for day in DAYS:
        result[day] = day_run(data, day)
        print(day, result[day]["geometry"],
              {scope: value["paired"]["pairs"] for scope, value in result[day]["scopes"].items()},
              flush=True)
    (HERE / "results.json").write_text(json.dumps(dict(dates=result, formal_confirmation="unscored",
                                         new_whole_scene_scoring=False), indent=2,
                                         allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
