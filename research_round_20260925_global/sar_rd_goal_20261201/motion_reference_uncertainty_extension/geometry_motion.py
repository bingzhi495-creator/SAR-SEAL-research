"""Geometry-only profile of the stationary alias in two public Newark CPHD apertures."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import stat
import sys

import numpy as np
from scipy.optimize import least_squares, minimize

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "phase_history_rd"))
from sample import C, metadata, pvp_array, PublicFile

DAYS = (
    ("20250123", "newark_january_search", 32578),
    ("20250128", "newark_jan28_search", 34785),
)
SPARSE_RECORDS = 33
MAX_REMOTE_METADATA_BYTES = 64 * 1024
SPEEDS = (2., 5., 10., 15.)
PROFILES = {
    "known_position_120m_each_axis": ((-120., -120.), (120., 120.)),
    "free_surface_5km_each_axis": ((-5000., -5000.), (5000., 5000.)),
    "free_height_minus30_to100m": ((-5000., -5000., -30.), (5000., 5000., 100.)),
}


def ordinary(path):
    for p in (path, *path.parents):
        st = p.lstat()
        if (p.name.lower() == "private" or p.is_symlink()
            or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("Expected an ordinary public CPHD metadata path")
    return path


class LocalHeaderAndPVP:
    """Use an exact existing header, plus byte-capped anonymous PVP only."""

    def __init__(self, folder):
        self.folder = ordinary(folder)
        self.note = json.loads(ordinary(folder / "object.json").read_text(encoding="utf-8-sig"))
        self.size, self.url, self.etag = (self.note[k] for k in ("size", "url", "etag"))
        self.pvp = None
        self.cache = []
        self.local_reads = 0
        self.remote_bytes = 0
        for path in sorted(folder.glob("*.bin")):
            m = re.fullmatch(r"(\d+)_(\d+)\.bin", path.name)
            if m is not None and int(m[2]) <= (1 << 20):
                start, length = map(int, m.groups())
                if ordinary(path).stat().st_size != length:
                    raise ValueError("Archived public byte interval has changed")
                self.cache.append((start, length, path))

    def local_part(self, start, amount):
        for offset, length, path in self.cache:
            if offset <= start and start + amount <= offset + length:
                with path.open("rb") as stream:
                    stream.seek(start - offset)
                    payload = stream.read(amount)
                assert len(payload) == amount
                self.local_reads += amount
                return payload
        return None

    def part(self, start, amount):
        data = self.local_part(start, amount)
        if data is None:
            raise ValueError("Required CPHD header or central PVP not found in ordinary cache")
        return data

    def exact_pvp(self, meta, indices):
        _, xml, blocks, _, _ = meta
        [ch] = xml.findall("Data/Channel")
        stride = int(xml.findtext("Data/NumBytesPVP"))
        offset, room = blocks["PVP"]
        position = offset + int(ch.findtext("PVPArrayByteOffset"))
        nvec = int(ch.findtext("NumVectors"))
        assert (position + stride * nvec <= offset + room and min(indices) >= 0 and max(indices) < nvec)
        requested = []
        frames = {}
        for i in sorted(set(indices)):
            lo = position + stride * i
            cached = self.local_part(lo, stride)
            if cached is None:
                requested.append((i, lo))
            else:
                frames[i] = cached
        if len(requested) * stride > MAX_REMOTE_METADATA_BYTES:
            raise ValueError("PVP metadata range budget exceeded")

        def case(item):
            i, lo = item
            source = PublicFile(self.url)
            source.size, source.etag = self.size, self.etag
            try:
                return i, source.part(lo, stride)
            finally:
                source.close()
        with ThreadPoolExecutor(max_workers=10) as workers:
            for idx, payload in workers.map(case, requested):
                frames[idx] = payload
                self.remote_bytes += len(payload)
        names = ("TxTime", "RcvTime", "FX1", "FX2", "TxPos", "RcvPos", "SRPPos")
        matrix = np.frombuffer(b"".join(frames[i] for i in indices), dtype=">f8").reshape(len(indices), -1)
        fields = {}
        for name in names:
            field = xml.find("PVP/" + name)
            off, count = int(field.findtext("Offset")), int(field.findtext("Size"))
            observed = matrix[:, off:off+count].copy()
            fields[name] = observed[:, 0] if count == 1 else observed
        if not np.all(np.diff(fields["TxTime"]) > 0):
            raise ValueError("The CPHD acquisition timing is not strictly ordered")
        return fields


def enu(origin):
    """WGS-84 local orthonormal basis, with each axis expressed in ECEF."""
    x, y, z = origin
    lon = np.arctan2(y, x)
    r = np.hypot(x, y)
    e2 = 6.6943799901413165e-3
    lat = np.arctan2(z, r*(1-e2))
    for _ in range(8):
        n = 6378137. / np.sqrt(1 - e2*np.sin(lat)**2)
        lat = np.arctan2(z + n*e2*np.sin(lat), r)
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    up = np.cross(east, north)
    basis = np.stack((east, north, up))
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), rtol=0., atol=2e-15)
    return basis


def times(pvp, midpoint):
    return (pvp["TxTime"] + pvp["RcvTime"]) * .5 - midpoint


def sensors(pvp):
    return np.stack([pvp["TxPos"], pvp["RcvPos"]])


def differential(platform, moving, static, basis):
    """Equivalent slant-range difference and its static-point Jacobian."""
    observed = platform - moving
    delta = static - moving
    reference = observed - delta
    length = np.linalg.norm(reference, axis=2)
    geom = np.linalg.norm(observed, axis=2)
    difference = (np.sum(delta**2, axis=1) - 2*np.sum(observed*delta, axis=2)) / (length + geom)
    grad = -np.mean(reference / length[..., None], axis=0) @ basis.T
    return difference.mean(axis=0), grad


def solve(platform, moving, anchor, basis, selected, limit, initial=None):
    lower, upper = map(np.array, limit)
    active = basis[:len(lower)]
    initial = np.zeros(len(lower)) if initial is None else np.clip(initial, lower, upper)

    def evaluate(offset, scope):
        state = anchor + offset @ active
        return differential(platform[:, scope], moving[scope], state, active)

    result = least_squares(lambda off: evaluate(off, selected)[0], initial,
                           jac=lambda off: evaluate(off, selected)[1], bounds=(lower, upper),
                           xtol=1e-10, ftol=1e-10, gtol=2e-10, max_nfev=180)
    candidate = result.x
    if not result.success:
        # In the nearly rank-deficient short aperture, retain an independently
        # optimized feasible witness; no global optimum is assumed.
        def squared(offset):
            v, j = evaluate(offset, selected)
            return float(np.mean(v ** 2)), 2. * (j.T @ v) / len(v)
        alternate = minimize(squared, candidate, jac=True, method="L-BFGS-B",
                             bounds=list(zip(lower, upper)), options=dict(maxiter=200, ftol=1e-15, gtol=1e-10))
        if squared(alternate.x)[0] < squared(candidate)[0]:
            candidate = alternate.x
    assert np.isfinite(candidate).all() and np.all(lower <= candidate) and np.all(candidate <= upper)
    return candidate, evaluate(candidate, slice(None))[0]


def motion_singular_values(pvp, anchor, basis, midpoint):
    """Velocity response left after nuisance projection, using one range sample per PVP."""
    geometry = sensors(pvp)
    stationary = np.broadcast_to(anchor, (len(pvp["TxTime"]), 3))
    _, position = differential(geometry, stationary, anchor, basis)
    moving = times(pvp, midpoint)[:, None] * position[:, :2]
    groups = {"known_position": np.empty((len(position), 0)), "surface_position": position[:, :2],
              "position_and_height": position, "position_height_range_bias":
                  np.column_stack((position, np.ones(len(position))))}
    result = {}
    for key, nuisance in groups.items():
        u, s, _ = np.linalg.svd(nuisance, full_matrices=False)
        accept = (s > 1e-10*s[0]) if len(s) else np.zeros(0, bool)
        filtered = moving - u[:, accept] @ (u[:, accept].T @ moving)
        value = np.linalg.svd(filtered, compute_uv=False) / np.sqrt(len(position))
        result[key] = dict(nuisance_rank=int(accept.sum()), residual_rms_metres_per_m_per_s=value.tolist())
    return result


def evaluate(pvp, midpoint, anchor, basis, sparse, wave, cell):
    t = times(pvp, midpoint)
    geometry = sensors(pvp)
    selected = np.arange(len(t))
    held = selected[1::2] if sparse else selected
    choose = selected[::2] if sparse else selected
    _, gradient = differential(geometry, np.broadcast_to(anchor, (len(t), 3)), anchor, basis)
    u = gradient[len(gradient)//2, :2]
    u /= np.linalg.norm(u)
    right = np.array([-u[1], u[0]])
    observations = {p: {str(speed): [] for speed in SPEEDS} for p in PROFILES}
    measured_checks = 0
    for speed in SPEEDS:
        for bearing in np.arange(8) * np.pi / 4.:
            v = speed * (np.cos(bearing)*u + np.sin(bearing)*right)
            moving = anchor + t[:, None] * (v @ basis[:2])
            first = None
            for mode, bounds in PROFILES.items():
                if mode == "free_height_minus30_to100m":
                    starts = [np.r_[first, height] for height in (0., -30., 100.)]
                else:
                    starts = [first]
                trials = [solve(geometry, moving, anchor, basis, choose, bounds, start) for start in starts]
                offset, err = min(trials, key=lambda pair: np.sum(pair[1][choose]**2))
                first = offset if len(offset) == 2 else first
                rms = np.sqrt(np.mean(err[held]**2))
                observations[mode][str(speed)].append([
                    rms, max(abs(err[held])), np.ptp(err[held]), np.linalg.norm(offset[:2]),
                    float(offset[2]) if len(offset) == 3 else 0.,
                ])
                if measured_checks < 8:
                    p = anchor + offset @ basis[:len(offset)]
                    direct = np.mean(np.linalg.norm(geometry-p, axis=2) -
                                     np.linalg.norm(geometry-moving, axis=2), axis=0)
                    np.testing.assert_allclose(err, direct, rtol=0., atol=1.5e-9)
                    measured_checks += 1
    output = {}
    for key, speeds in observations.items():
        result = output[key] = {}
        for speed, values in speeds.items():
            a = np.asarray(values)
            result[speed] = dict(rms_range_min_median_max_m=np.quantile(a[:, 0], [0., .5, 1.]).tolist(),
                                 max_absolute_range_median_max_m=np.quantile(a[:, 1], [.5, 1.]).tolist(),
                                 moving_curvature_extent_median_m=float(np.median(a[:, 2])),
                                 fitted_horizontal_median_max_m=np.quantile(a[:, 3], [.5, 1.]).tolist(),
                                 fitted_static_height_min_max_m=np.quantile(a[:, 4], [0., 1.]).tolist(),
                                 directions_exceeding_range_cell_rms=int((a[:, 0] >= cell).sum()),
                                 directions_exceeding_range_cell_extent=int((a[:, 2] >= cell).sum()),
                                 median_rms_phase_cycles_known_global_phase=float(np.median(2*a[:, 0]/wave)))
    zero = np.broadcast_to(anchor, (len(t), 3))
    fitted, residual = solve(geometry, zero, anchor, basis, choose, PROFILES["free_height_minus30_to100m"])
    assert np.array_equal(fitted, np.zeros(3)) and np.array_equal(residual, np.zeros(len(t)))
    return dict(pvp_records=len(t), fit_records=len(choose), independent_holdout_records=len(held) if sparse else 0,
                transmit_span_s=float(np.ptp(pvp["TxTime"])), direct_formula_comparisons=measured_checks,
                zero_motion_static_exact=True, profiles=output,
                local_range_velocity_information=motion_singular_values(pvp, anchor, basis, midpoint))


def inspect(data, day, folder, start256):
    source = LocalHeaderAndPVP(data / folder / "cphd_ranges")
    meta = metadata(source)
    short = pvp_array(source, meta, start256, 256)[1]
    [ch] = meta[1].findall("Data/Channel")
    count = int(ch.findtext("NumVectors"))
    indices = np.rint(np.linspace(0, count-1, SPARSE_RECORDS)).astype(int)
    full = source.exact_pvp(meta, indices)
    anchor = np.median(short["SRPPos"], axis=0)
    center = (full["TxTime"] + full["RcvTime"])*.5
    midpoint = .5*(center[0] + center[-1])
    basis = enu(anchor)
    wave = C / np.median((short["FX1"] + short["FX2"]) *.5)
    bin_m = C / (2. * np.median(short["FX2"] - short["FX1"]))
    short_mid = float(np.mean((short["TxTime"] + short["RcvTime"])*.5))
    summary = dict(date=day, source_url=source.url, immutable_etag=source.etag,
                   source_object_length_bytes=source.size, declared_vectors=count,
                   fresh_pvp_metadata_bytes=source.remote_bytes, local_metadata_bytes_reused=source.local_reads,
                   signal_bytes_read=0, center_wavelength_m=float(wave), range_resolution_m=float(bin_m),
                   synthetic_horizontal_velocities_mps=list(SPEEDS), direction_count=8,
                   simulated_point_at_provider_reference=True, AIS_positions_or_labels_read=False,
                   full_aperture=evaluate(full, midpoint, anchor, basis, True, wave, bin_m),
                   central_256=evaluate(short, short_mid, anchor, basis, False, wave, bin_m))
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "geometry.json")
    args = parser.parse_args()
    outcomes = {}
    for day, folder, start in DAYS:
        outcomes[day] = inspect(args.data.absolute(), day, folder, start)
        temp = outcomes[day]
        print(day, temp["fresh_pvp_metadata_bytes"], temp["full_aperture"]["transmit_span_s"], flush=True)
    args.output.write_text(json.dumps(outcomes, indent=2, allow_nan=False) + "\n", encoding="utf-8")
