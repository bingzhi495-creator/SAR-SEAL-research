"""Test held-out conjugate-side prediction with the ordinary West replay."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_short_vh_guard_iq_prediction"))
import guard_iq as reader


ARMS = ("original", "ordinary_guard", "shifted_conjugate", "synchronous_conjugate")
TRAIN_EXPOSURES = 300


def gain(side, center):
    """Estimate coefficients in each half and score the opposite half."""
    values = []
    for first, second in ((0, 32), (32, 0)):
        x, test = side[:, first:first + 32], side[:, second:second + 32]
        y, hold = center[:, first:first + 32], center[:, second:second + 32]
        rms = np.sqrt(np.mean(abs(x) ** 2, axis=1, keepdims=True))
        rms = np.where(rms > 0, rms, 1.0)
        x, test = x / rms, test / rms
        xt = x.conj().swapaxes(1, 2)
        a = xt @ x / 32 + .5 * np.eye(x.shape[-1])
        coef = np.linalg.solve(a, xt @ y / 32)
        scale = np.sum(abs(hold) ** 2, axis=(1, 2))
        values.append(1 - np.sum(abs(hold - test @ coef) ** 2, axis=(1, 2)) / scale)
    return np.mean(values, axis=0)


def estimates(windows):
    z = np.asarray(windows, dtype=np.complex128)
    s, y = z[..., reader.SIDES], z[..., 7:10]
    cs = s.conj()
    shift = np.roll(cs.reshape(len(s), 2, 32, s.shape[-1]), 7, axis=2).reshape(s.shape)
    plain = gain(s, y)
    aligned = gain(np.concatenate((s, cs), axis=-1), y)
    control = gain(np.concatenate((s, shift), axis=-1), y)
    return np.column_stack((plain, control - plain, aligned - plain))


def synthetic_checks():
    rng = np.random.default_rng(512)
    z = np.zeros((2, 64, 17), dtype=np.complex128)
    source = rng.normal(size=(2, 64)) + 1j * rng.normal(size=(2, 64))
    z[:, :, 1] = source
    z[0, :, 7:10] = source[0, :, None]
    z[1, :, 7:10] = source[1, :, None].conj()
    check = estimates(z)
    np.testing.assert_allclose(estimates(z * np.exp(.63j)), check, atol=1e-12)
    np.testing.assert_allclose(estimates(np.roll(z, 32, axis=1)), check, atol=1e-12)
    np.testing.assert_allclose(check[:, 0], reader.held_gain(z[..., reader.SIDES], z[..., 7:10]), atol=1e-12)
    assert check[0, 0] > .85 and check[1, 2] > .55
    assert check[1, 2] - check[1, 1] > .45
    return check.tolist()


def design(calls, measured, arm):
    increment = measured[:, arm] if arm else np.zeros(len(measured))
    return np.column_stack((calls[:, 0], measured[:, 0], increment))


def fit_head(samples, targets):
    scale = StandardScaler().fit(samples)
    x = np.column_stack((scale.transform(samples), np.ones(len(samples))))
    weights = np.where(targets, .5 / targets.sum(), .5 / (~targets).sum())
    params = first = second = np.zeros(x.shape[1])
    for step in range(1, TRAIN_EXPOSURES + 1):
        ridge = .01 * params.copy()
        ridge[-1] = 0
        grad = x.T @ (weights * (expit(x @ params) - targets)) + ridge
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad ** 2
        lr = .0002 + (.02 - .0002) * (1 + np.cos(np.pi * (step - 1) / (TRAIN_EXPOSURES - 1))) / 2
        params = params - lr * (first / (1 - .9 ** step)) / (np.sqrt(second / (1 - .999 ** step)) + 1e-8)
    return scale, params


def fit(r, project, data):
    cases, observations, targets = [], [], []
    summary = {}
    for day in reader.DAYS[:2]:
        bank = r.engine.open_bank(data, project, day, "train")
        cal = r.engine.original(data, day, "full")
        assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
        ids, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        calls, target = bank.calls[ids[roles > 0]], roles[roles > 0] == 2
        values = reader.measure(r, project, data, day, calls)
        keep = np.isfinite(values).all(axis=1)
        cases.append(calls[keep])
        targets.append(target[keep])
        observations.append(values[keep])
        summary[day] = dict(ship=int(target[keep].sum()), explicit_nonship=int((~target[keep]).sum()),
                            calibration_center_overlap=0)
    calls, measured, y = np.concatenate(cases), np.concatenate(observations), np.concatenate(targets)
    summary["fit_recipe"] = dict(full_batch=len(y), updates=TRAIN_EXPOSURES,
                                 candidate_slots=len(y) * TRAIN_EXPOSURES,
                                 parameters=4, initialization="zero", balanced_binary=True,
                                 learning_rate_start=.02, learning_rate_end=.0002, l2=.01)
    return [fit_head(design(calls, measured, arm), y) for arm in range(3)], summary


def frames(r, cfar, project, data, day, models):
    calls = r.engine.original(data, day, "full")
    measured = reader.measure(r, project, data, day, calls)
    support = np.isfinite(measured).all(axis=1)
    result = np.full_like(measured, np.nan)
    for j, (scale, params) in enumerate(models):
        x = scale.transform(design(calls[support], measured[support], j))
        result[support, j] = x @ params[:-1] + params[-1]
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in reader.DAYS[:2])
    print(day, len(calls), int(support.sum()), flush=True)
    return graph, calls, result


def run(project, data, destination):
    print("Synthetic support and rotation controls", synthetic_checks(), flush=True)
    spec = spec_from_file_location("_guard_conjugate_replay", PUBLIC / "west_rd_path_prominence/path_prominence.py")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.ARMS = replay.scene.ARMS = ARMS
    replay.HERE = HERE
    replay.fit, replay.frames = fit, frames
    with patch.object(reader, "estimates", estimates):
        replay.run(project, data, destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        from hashlib import sha256

        names = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_west_conjugate_") as scratch:
            out = Path(scratch)
            run(args.project, args.data, out)
            assert all((out / name).read_bytes() == (HERE / name).read_bytes() for name in names)
        receipt = {name: sha256((HERE / name).read_bytes()).hexdigest() for name in names}
        (HERE / "verification.json").write_text(json.dumps({"byte_exact": receipt}, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
