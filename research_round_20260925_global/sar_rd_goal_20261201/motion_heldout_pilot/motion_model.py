"""Bistatic path matching and held-out CPHD power on frozen trajectories."""
import numpy as np
from scipy.optimize import root

C = 299792458.


def state(point, velocity, sensor, sensor_velocity):
    baseline = sensor - point
    norms = np.linalg.norm(baseline, axis=1)
    rate = np.sum((baseline / norms[:, None]) * (sensor_velocity - velocity))
    return np.array([norms.sum(), rate])


def equivalent_start(anchor, velocity, basis, sensor, sensor_velocity):
    """Match a freely translated moving point to the static anchor's center observables."""
    target = state(anchor, np.zeros(3), sensor, sensor_velocity)

    def residual(change):
        point = anchor + change @ basis
        return state(point, velocity, sensor, sensor_velocity) - target

    def jacobian(change):
        return np.column_stack([.5 * (residual(change + d) - residual(change - d)) for d in np.eye(2)])

    solution = root(residual, np.zeros(2), jac=jacobian, tol=1e-9)
    if not np.isfinite(solution.x).all() or np.max(abs(residual(solution.x))) > 1e-6:
        raise ValueError("Static and moving hypotheses could not be matched at the central clock")
    return anchor + solution.x @ basis


def path_range(points, speeds, pvp, t0):
    """Full bistatic path relative to the CPHD scene reference, in metres."""
    tx, rx, ref = (pvp[name] for name in ("TxPos", "RcvPos", "SRPPos"))
    trajectory = points[:, None, :] + (pvp["TxTime"] - t0)[None, :, None] * speeds[:, None, :]
    actual = np.linalg.norm(tx - trajectory, axis=-1) + np.linalg.norm(rx - trajectory, axis=-1)
    baseline = np.linalg.norm(tx - ref, axis=-1) + np.linalg.norm(rx - ref, axis=-1)
    return actual - baseline


def coherent_power(points, speeds, pvp, wave, sign, t0):
    distances = 2. * wave["relative_range_m"]
    signal = wave["range_compressed"]
    taper = np.hanning(signal.shape[0])
    scaling = np.dot(taper, taper)
    estimates = []
    for start in range(0, len(points), 256):
        total = path_range(points[start:start + 256], speeds[start:start + 256], pvp, t0)
        fractional = (total - distances[0]) / (distances[1] - distances[0])
        lower = np.floor(fractional).astype(int)
        usable = np.all((lower >= 0) & (lower < len(distances) - 1), axis=1)
        take = lower[usable]
        weights = fractional[usable] - take
        pulse = np.arange(len(taper))
        z = (1 - weights) * signal[pulse, take] + weights * signal[pulse, take + 1]
        tint = np.exp(-sign * 2j * np.pi / C * wave["centered_carrier_hz"] * total[usable])
        result = np.full(len(lower), np.nan)
        result[usable] = np.abs((z * tint) @ taper) ** 2 / scaling
        estimates.extend(result)
    return np.asarray(estimates)
