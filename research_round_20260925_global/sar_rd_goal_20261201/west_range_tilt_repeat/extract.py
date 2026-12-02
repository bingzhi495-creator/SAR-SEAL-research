"""Read paired slant-range/Doppler shape from disjoint measured pulse windows."""

import argparse
from collections import Counter
import importlib.util
from io import BytesIO
from pathlib import Path
import sys
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("native_window_extract", HERE.parent / "west_native_window_transfer/extract.py")
native = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = native
spec.loader.exec_module(native)

CHART_COUNTS = {"20200724": 379, "20200824": 187, "20200910": 301}
HALF = 64
TAPS = np.arange(-4, 5)
FREQUENCIES = (TAPS[None, :] + np.array([0, 16])[:, None]) % HALF
HANN = np.hanning(HALF)
BATCH = 128
FEATURES = ("rho", "range_sd", "doppler_sd", "center_mass")


def summarize_power(power):
    """A squared-magnitude matrix with frequency on rows and slant range on columns."""
    total = power.sum(axis=(-2, -1), keepdims=True)
    records = np.divide(power, total, out=np.zeros_like(power), where=total > 0.)
    valid = (total[..., 0, 0] > 0.) & np.isfinite(total[..., 0, 0])
    range_mean = records.sum(axis=-2) @ TAPS
    freq_mean = records.sum(axis=-1) @ TAPS
    centered_range = TAPS - range_mean[..., None]
    centered_freq = TAPS - freq_mean[..., None]
    range_sd = np.sqrt(np.sum(records.sum(axis=-2) * centered_range ** 2, axis=-1))
    freq_sd = np.sqrt(np.sum(records.sum(axis=-1) * centered_freq ** 2, axis=-1))
    cov = np.sum(records * centered_freq[..., :, None] * centered_range[..., None, :], axis=(-2, -1))
    product = range_sd * freq_sd
    rho = np.divide(cov, product, out=np.zeros_like(cov), where=product > 0.).clip(-1., 1.)
    center_mass = records[..., 3:6, 3:6].sum(axis=(-2, -1))
    result = np.stack((rho, range_sd, freq_sd, center_mass), axis=-1)
    return result, valid


def summarize(trace):
    if trace.ndim != 3 or trace.shape[1:] != (2 * HALF, len(TAPS)):
        raise ValueError("Expected nine rails over a contiguous 128-pulse trace")
    segments = trace.reshape(len(trace), 2, HALF, len(TAPS))
    spectrum = np.fft.fft(segments * HANN[None, None, :, None], axis=2)
    selected = np.take(spectrum, FREQUENCIES, axis=2).swapaxes(1, 2)
    return summarize_power(np.abs(selected) ** 2)


def geometry(prm, coords, count, phase_coordinates):
    center, row, col = coords.T
    geo = prm[0]
    ticks = center.astype(int)[:, None] + np.arange(-HALF, HALF)
    rails = col[:, None] + TAPS
    bins, _, _ = phase_coordinates(prm, ticks[:, :, None], row[:, None, None], rails[:, None, :])
    valid = ((ticks[:, 0] >= 0) & (ticks[:, -1] < count)
             & np.all((bins >= 0.) & (bins < 511.), axis=(1, 2)))
    valid &= np.all(geo.valid(geo.pulse(row)[:, None], rails), axis=1)
    return bins, valid


def support(params, coords, count, phase_coordinates):
    return np.logical_and.reduce([geometry(p, coords, count, phase_coordinates)[1] for p in params])


def measure(raw, prm, coords, phase_coordinates):
    """Return true/shifted by early/late by feature, with observed nondegenerate rows."""
    bins, valid = geometry(prm, coords, len(raw), phase_coordinates)
    output = np.zeros((len(coords), 2, 2, len(FEATURES)), dtype=np.float32)
    if valid.any():
        center, row, col = coords[valid].T
        pulses = center.astype(int)[:, None] + np.arange(-HALF, HALF)
        left = bins[valid].astype(int)
        fraction = bins[valid] - left
        signal = (1. - fraction) * raw[pulses[:, :, None], left] + fraction * raw[pulses[:, :, None], left + 1]
        middle = center - .5
        freq = phase_coordinates(prm, middle[:, None], row[:, None], col[:, None] + TAPS)
        offset = pulses[:, :, None] - middle[:, None, None]
        phase = offset * freq[1][:, None, :] + .5 * offset ** 2 * freq[2][:, None, :]
        result, positive = summarize(signal * np.exp(-2j * np.pi * phase))
        good = positive.all(axis=(1, 2)) & np.isfinite(result).all(axis=(1, 2, 3))
        selected = np.flatnonzero(valid)
        output[selected[good]] = result[good]
        valid[selected[~good]] = False
    return output, valid


def supported_crops(project, view, tree, chart, swath, count, api):
    _, _, params, indexes, coords, margin, measured, nominal, width = native.crop_geometry(
        project, view, tree, chart, swath, count, api)
    eligible = np.flatnonzero(measured[:, 1])
    good = np.empty(len(eligible), bool)
    for start in range(0, len(eligible), BATCH):
        idx = eligible[start:start + BATCH]
        good[start:start + BATCH] = support(params, coords[idx], count, api[7])
    selected = eligible[good]
    return count, swath, params, indexes[selected], coords[selected], margin[selected], width[selected], nominal[selected, 1]


class Bank:
    def __init__(self, size):
        self.owner = np.full((2, size), -1, int)
        self.width = np.zeros((2, size), np.int8)
        self.margin = np.full((2, size), -np.inf)
        self.swath = np.zeros((2, size), np.int8)
        self.nominal = np.zeros((2, size), bool)
        self.measured = np.zeros((2, size), bool)
        self.values = np.zeros((size, 2, 2, 2, len(FEATURES)), dtype=np.float32)

    def retain(self, pol, raw, chart, crop, phase_coordinates):
        _, swath, params, sites, coords, margin, width, nominal = crop
        own_margin = self.margin[pol, sites]
        deep = self.width[pol, sites]
        inside = (margin > own_margin) | ((margin == own_margin) & (chart < self.owner[pol, sites]))
        good = np.flatnonzero((width > deep) | ((width == deep) & inside))
        selected = sites[good]
        self.owner[pol, selected] = chart
        self.width[pol, selected] = width[good]
        self.margin[pol, selected] = margin[good]
        self.swath[pol, selected] = int(swath)
        self.nominal[pol, selected] = nominal[good]
        for offset in range(0, len(good), BATCH):
            indexes = good[offset:offset + BATCH]
            features, live = measure(raw, params[pol], coords[indexes], phase_coordinates)
            self.measured[pol, sites[indexes]] = live
            self.values[sites[indexes], :, :, pol, :] = features

    def write(self, data, day, view):
        for shared in (self.owner, self.width, self.swath, self.nominal):
            np.testing.assert_array_equal(shared[0], shared[1])
        measured = self.measured.all(axis=0)
        self.values[~measured] = 0.
        if not np.isfinite(self.values).all():
            raise ValueError("Feature readout contains non-finite values")
        arrays, counts = {}, {}
        offset = 0
        for scope, calls in view.calls.items():
            rows = view.inverse[offset:offset + len(calls)]
            offset += len(calls)
            arrays.update({f"{scope}_calls": calls, f"{scope}_measured": measured[rows],
                           f"{scope}_values": self.values[rows],
                           f"{scope}_swath": np.where(measured[rows], self.swath[0, rows], 0),
                           f"{scope}_nominal": measured[rows] & self.nominal[0, rows]})
            counts[scope] = dict(rows=len(rows), complete9rails_128=int(measured[rows].sum()),
                                 long_center_supported=int((self.width[0, rows] == 3).sum()),
                                 geometric_support=int((self.owner[0, rows] >= 0).sum()))
        output = native.ordinary(data) / HERE.name
        output.mkdir(exist_ok=True)
        pending = native.ordinary(output) / f"{day}_tilt.part"
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        pending.replace(pending.with_suffix(".npz"))
        print(day, counts, flush=True)


def run(data, project, days):
    api = native.bind(project)
    chunk, snapshot, zstandard = api[-3:]
    ready = {day: native.prepare(data, project, day, api) for day in days}
    banks = {day: Bank(len(view.xy)) for day, (view, _) in ready.items()}
    roster, remaining = {}, Counter()
    for day in days:
        with native.load(data / "native_rd_chart_rerank/derived" / f"{day}_chart.npz") as data_rows:
            charts = data_rows["ids"]
        if len(charts) != CHART_COUNTS[day] or len(np.unique(charts)) != len(charts):
            raise ValueError("The ordinary chart roster is incomplete")
        for chart in charts:
            if chart in roster:
                raise ValueError("One chart cannot belong to two distinct acquisitions")
            roster[chart] = day
        remaining[day] = 2 * len(charts)

    root = native.ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    size = int(native.ordinary(root / "length.txt").read_text())
    for i in range((size + chunk - 1) // chunk):
        native.ordinary(root / f"{i:05d}.bin")
    source = snapshot(root)
    if source.limit != source.total or source.total != size:
        raise ValueError("The ordinary publisher archive is incomplete")
    print(f"Streaming {len(roster)} VV/VH pairs from the existing {size / 1e9:.2f} GB archive", flush=True)
    seen, geometries = set(), {}
    with zstandard.ZstdDecompressor().stream_reader(source, closefd=False) as stream, \
            tarfile.open(fileobj=stream, mode="r|", bufsize=2 ** 20) as archive:
        for member in archive:
            match = native.MEMBER.fullmatch(Path(member.name).name)
            if match is None:
                continue
            _, pol, day, swath, chart = match.groups()
            chart = int(chart)
            if chart not in roster:
                continue
            if day != roster[chart] or (chart, pol) in seen or not member.isfile() or not 0 < member.size < 16_000_000:
                raise ValueError("A publisher archive member did not match the registered pair")
            raw = np.load(BytesIO(archive.extractfile(member).read()), allow_pickle=False)
            if raw.ndim != 2 or raw.shape[1] != 512 or raw.dtype != np.complex64 or not np.isfinite(raw).all():
                raise ValueError("Expected original finite complex64 range-compressed samples")
            first = chart not in geometries
            view, tree = ready[day]
            if first:
                geometries[chart] = supported_crops(project, view, tree, chart, swath, len(raw), api)
            crop = geometries[chart]
            if crop[:2] != (len(raw), swath):
                raise ValueError("The VV and VH crop geometries differ")
            banks[day].retain(native.POLARIZATIONS.index(pol), raw, chart, crop, api[7])
            if not first:
                del geometries[chart]
            seen.add((chart, pol))
            remaining[day] -= 1
            if len(seen) % 100 == 0:
                print(f"{len(seen)}/{2 * len(roster)} members, {source.offset / 1e9:.2f} GB scanned", flush=True)
            if not remaining[day]:
                banks[day].write(data, day, view)
            if not any(remaining.values()):
                break
    if any(remaining.values()):
        raise ValueError(f"Expected more publisher members: {dict(remaining)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("days", choices=native.DAYS, nargs="+")
    args = parser.parse_args()
    if len(set(args.days)) != len(args.days):
        parser.error("Use each date once")
    run(args.data.absolute(), args.project.absolute(), args.days)
