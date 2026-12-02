"""Newark historical CPHD motion predictions on separated held-out windows."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np
from pyproj import Transformer
import requests
from scipy.ndimage import distance_transform_edt

from motion_model import coherent_power, equivalent_start, path_range, state

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "phase_history_rd"), str(PUBLIC)]
from west_native_window_transfer.extract import ordinary
from newark_longer_cpi28 import source as central_source
import sample

N_TEST = 16
VECTOR_OFFSET = 14_000
CONTROL_COUNT = 4
VELOCITIES = np.array([(0., 0.), (-6., 0.), (-3., 0.), (3., 0.), (6., 0.),
                       (0., -6.), (0., -3.), (0., 3.), (0., 6.)])


class MemoryRanges(sample.PublicFile):
    def part(self, start, count):
        end = start + count - 1
        if not self.etag or not (0 < count <= 8 << 20 and 0 <= start <= end < self.size):
            raise ValueError("Only bounded ranges of the historical object may be read")
        head = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity", "If-Match": self.etag}
        with self.session.get(self.url, params={"verify_bytes": f"{start}-{end}"}, headers=head, stream=True,
                              timeout=(12, 40), allow_redirects=False) as response:
            response.raise_for_status()
            expected = f"bytes {start}-{end}/{self.size}"
            if (response.status_code != 206 or response.headers.get("Content-Range") != expected
                    or response.headers.get("ETag") != self.etag):
                raise ValueError("The public CPHD range or object identity changed")
            raw = response.raw.read(count + 1)
            if len(raw) != count:
                raise ValueError("The CPHD response did not have the requested byte count")
        self.total_read += count
        return raw


def window(reader, meta, start, count):
    channel, p = sample.pvp_array(reader, meta, start, count)
    n = int(channel.findtext("NumSamples"))
    dtype = np.dtype(sample.FORMATS[meta[4]])
    stride = n * 2 * dtype.itemsize
    origin = meta[2]["SIGNAL"][0] + int(channel.findtext("SignalArrayByteOffset"))
    raw = reader.part(origin + start * stride, count * stride)
    buf = np.frombuffer(raw, dtype=dtype).reshape(count, n, 2)
    iq = (buf[:, :, 0].astype(float) + 1j * buf[:, :, 1]) * p.get("AmpSF", np.ones(count))[:, None]
    assert np.isfinite(iq).all() and np.all(np.diff(p["TxTime"]) > 0)
    assert "SIGNAL" not in p or (p["SIGNAL"] == 1).all()
    return p, sample.calculate(meta[3], iq, p)


def seen_points(data):
    folder = data / "newark_jan28_search"
    with np.load(ordinary(folder / "plane_cache.npz"), allow_pickle=False) as p, \
            np.load(ordinary(folder / "water_domain.npz"), allow_pickle=False) as w:
        xyz, basis, active, strength = (p[k] for k in ("xyz", "basis", "active", "short_aperture"))
        far_wet = distance_transform_edt(~w["water"]) > 5
    strong = np.flatnonzero(active & far_wet & np.isfinite(strength) & (strength > 0))
    ordered = strong[np.argsort(-strength.ravel()[strong], kind="stable")]
    points = xyz.reshape(-1, 3)
    land = []
    for idx in ordered:
        if all(np.linalg.norm(points[idx] - q) > 300. for q in land):
            land.append(points[idx])
            if len(land) == CONTROL_COUNT:
                break

    cached = data / "newark_subaperture28" / "reference.npz"
    with np.load(ordinary(cached), allow_pickle=False) as refs:
        ll = refs["bracket60"]
    positions = np.column_stack(Transformer.from_crs(4979, 4978, always_xy=True).transform(
        ll[:, 0], ll[:, 1], np.zeros(len(ll))))
    # Keep the historical ECEF imaging plane used by the original CPHD evaluation.
    planar = points[0] + ((positions - points[0]) @ basis.T) @ basis
    return basis, {"ais_reference_window": planar, "charted_nonwater_controls": np.asarray(land)}


def sensor_mid(p):
    t = p["TxTime"] - p["TxTime"].mean()
    series = np.stack((p["TxPos"], p["RcvPos"]), axis=1)
    mean = series.mean(axis=0)
    velocity = np.einsum("t,tij->ij", t, series - mean) / np.dot(t, t)
    return mean, velocity


def anchor_grid(center, basis, sensor):
    vector = (sensor.mean(axis=0) - center) @ basis.T
    radial = vector / np.linalg.norm(vector)
    other = np.array([-radial[1], radial[0]])
    rng, az = np.meshgrid(np.arange(-36., 36.01, .5), np.arange(-96., 96.01, 8.))
    return center + (rng.ravel()[:, None] * radial + az.ravel()[:, None] * other) @ basis


def forward_axis(basis, sensor_velocity):
    projected = sensor_velocity.mean(axis=0) @ basis.T
    e = projected / np.linalg.norm(projected)
    return np.stack((e, [-e[1], e[0]])) @ basis


def summary(trials):
    if not trials:
        return dict(sites=0)
    raw = np.asarray([r["transfer_db"] for r in trials])
    differences = np.asarray([r["median_span"] for r in trials])
    return dict(sites=len(trials), evaluated_train_to_test_directions=raw.size,
                moving_selected=int((np.asarray([r["selected"] for r in trials]) != 0).sum()),
                selected_moving_beats_static=int((raw > 0.).sum()),
                median_heldout_db=float(np.median(raw)),
                minimum_heldout_db=float(raw.min()), maximum_heldout_db=float(raw.max()),
                middle_candidate_adjustment_m_median=float(np.median([r["center_adjustment_m"] for r in trials])),
                median_bistatic_path_template_span_m=float(np.median(differences)))


def trial(center, basis, cp, cw, comparisons, sg):
    t0 = float(cp["TxTime"].mean())
    sensor, velocity = sensor_mid(cp)
    grid = anchor_grid(center, basis, sensor)
    train = coherent_power(grid, np.zeros_like(grid), cp, cw, sg, t0)
    if not np.isfinite(train).any():
        return None
    anchor = grid[np.nanargmax(train)]
    speeds = VELOCITIES @ forward_axis(basis, velocity)
    points = np.array([equivalent_start(anchor, v, basis, sensor, velocity) for v in speeds])
    if np.max(np.linalg.norm(points - anchor, axis=1)) > 1000.:
        return None
    calibration = np.array([state(q, u, sensor, velocity) for q, u in zip(points, speeds, strict=True)])
    np.testing.assert_allclose(calibration, np.broadcast_to(calibration[0], calibration.shape), rtol=0, atol=1.1e-6)
    turn, span = [], []
    for p, bank in comparisons:
        values = coherent_power(points, speeds, p, bank, sg, t0)
        if not (np.isfinite(values) & (values > 0.)).all():
            return None
        turn.append(10 * np.log10(values / values[0]))
        paths = path_range(points, speeds, p, t0)
        span.append(float(np.ptp(paths, axis=0).mean()))
    selections = np.argmax(turn, axis=1)
    return dict(transfer_db=[float(turn[1][selections[0]]), float(turn[0][selections[1]])],
                selected=selections, median_span=float(np.median(span)), center_adjustment_m=float(np.linalg.norm(anchor-center)))


def run(data, output):
    ordinary(data)
    center_dir = ordinary(data / "newark_jan28_search" / "cphd_ranges")
    center = central_source.Original()
    assert center.folder.resolve() == center_dir.resolve()
    for _, _, path in center.channels:
        ordinary(path)
    meta = sample.metadata(center)
    ch, _ = sample.pvp_array(center, meta, central_source.START, 1)
    n = int(ch.findtext("NumVectors"))
    center_index = central_source.START + 32
    offsets = [int(center_index + d) - N_TEST // 2 for d in (-VECTOR_OFFSET, VECTOR_OFFSET)]
    assert 0 <= offsets[0] < offsets[1] < offsets[1] + N_TEST <= n
    central, wave = window(center, meta, central_source.START, 64)
    remote = MemoryRanges(center.info["url"])
    remote.size, remote.etag = center.size, center.info["etag"]
    try:
        comparison = [window(remote, meta, start, N_TEST) for start in offsets]
    finally:
        remote.close()
    t0 = float(central["TxTime"].mean())
    basis, subsets = seen_points(data)
    records = {}
    for role, positions in subsets.items():
        tests = [value for p in positions if (value := trial(p, basis, central, wave, comparison, meta[3])) is not None]
        records[role] = dict(eligible_anchors=len(positions), **summary(tests))
    out = dict(date="20250128", support="anonymous public phase history and prior ordinary reference positions",
               central_pulses=64, remote_pulses_each=N_TEST, remote_vector_indices=offsets,
               remote_centers_relative_s=[float(p["TxTime"].mean() - t0) for p, _ in comparison],
               remote_actual_separation_s=float(np.diff([p["TxTime"].mean() for p, _ in comparison])[0]),
               public_object_bytes=remote.size, remote_measured_bytes=remote.total_read,
               range_direct_error=[b["aq"]["checked_fast_direct_rel_error"] for _, b in [(central, wave), *comparison]],
               motion_velocity_truth=False, identity_reviewed=False, formal_confirmation_scored=False,
               motion_grid_m_per_s=VELOCITIES.tolist(), results=records)
    output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out["results"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "results.json")
    args = p.parse_args()
    run(args.data, args.output)
