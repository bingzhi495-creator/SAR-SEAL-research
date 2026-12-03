"""Cross-validated side-track IQ prediction on existing 64 by 17 VH windows."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_short_cnn_scene"))
from vh_reader import BASE, ground_positions, utm, window_parts

DAYS = ("20200719", "20200724", "20200824", "20200910")
ARMS = ("original", "magnitude_ratio", "time_shift_guard", "same_pulse_guard")
SIDES = np.r_[0:5, 12:17]
PENALTY = .5
WIDTH = 32


def held_gain(guard, center):
    verify = []
    for start, finish in ((0, WIDTH), (WIDTH, 0)):
        train = guard[:, start:start + WIDTH]
        held = guard[:, finish:finish + WIDTH]
        rms = np.sqrt(np.mean(abs(train)**2, axis=1, keepdims=True))
        rms = np.where(rms > 0, rms, 1.)
        x, z = train / rms, held / rms
        y_train, y_held = center[:, start:start + WIDTH], center[:, finish:finish + WIDTH]
        xt = x.conj().swapaxes(1, 2)
        coefficients = np.linalg.solve(xt @ x / WIDTH + PENALTY * np.eye(len(SIDES)), xt @ y_train / WIDTH)
        residual = np.sum(np.abs(y_held - z @ coefficients)**2, axis=(1, 2))
        scale = np.sum(abs(y_held)**2, axis=(1, 2))
        verify.append(1 - residual / scale)
    return np.mean(verify, axis=0)


def estimates(samples):
    z = np.asarray(samples, dtype=np.complex128)
    target, guard = z[..., 7:10], z[..., SIDES]
    center_power = (abs(target)**2).mean(axis=(1, 2))
    guard_power = (abs(guard)**2).mean(axis=(1, 2))
    ratio = 10 * np.log10(center_power / guard_power)
    sham = np.roll(guard.reshape(len(guard), 2, WIDTH, len(SIDES)), 7, axis=2).reshape(guard.shape)
    return np.column_stack((ratio, held_gain(sham, target), held_gain(guard, target)))


def measure(r, project, data, day, calls):
    positions = calls[:, 1:].astype(int)
    xy, lon, lat, zone = ground_positions(r, project, data, day, positions)
    return measure_at(r, BASE.source_dir(project, day), day, xy, lon, lat, zone)


def chip_centers(r, source_dir, day, xy, lon, lat, zone, *, expected_product=None):
    """Yield geometry-aligned chip centers before window admission."""
    tree = cKDTree(xy)
    radar = r.native.radar
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    for path in sorted(source_dir.glob("*-vh-*-VD_*_rescaled.npy")):
        key = pattern.fullmatch(path.name)
        assert key is not None
        meta = ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{key[7]}.xml")).getroot()
        product = meta.findtext("SARData/SARProduct")
        assert product.split("_")[5][:8] == day
        if expected_product is not None and product != expected_product:
            raise ValueError(f"VH metadata does not match the admitted acquisition for {day}")
        raw = np.load(path, allow_pickle=False, mmap_mode="r")
        assert raw.shape[1] == 512 and raw.dtype == np.complex64
        parameters = radar.sensor_parameters(meta, radar.SAFE[1], len(raw))
        geo = parameters[0]
        world = utm(geo.longitudes, geo.latitudes, zone)
        middle = world.mean(axis=0)
        radius = np.linalg.norm(world - middle, axis=1).max() + 100.
        ids = np.asarray(tree.query_ball_point(middle, radius), dtype=int)
        if not len(ids):
            continue
        row, col = radar.inverse_bilinear(geo, lat[ids], lon[ids])
        inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
        ids, row, col = ids[inside], row[inside], col[inside]
        if not len(ids):
            continue
        center = np.rint(geo.pulse(row) + .5).astype(int)
        x = np.rint(radar.phase_coordinates(parameters, center - .5, row, col)[0]).astype(int)
        yield raw, geo, ids, row, center, x


def measure_at(r, source_dir, day, xy, lon, lat, zone, *, expected_product=None, aperture=window_parts):
    """Apply the fixed VH window and guard readouts to registered ground positions."""
    best = np.full(len(xy), -np.inf)
    result = np.full((len(xy), 3), np.nan)
    for raw, geo, ids, row, center, x in chip_centers(
            r, source_dir, day, xy, lon, lat, zone, expected_product=expected_product):
        valid = geo.valid(center, x)
        ids, row, center, x = ids[valid], row[valid], center[valid], x[valid]
        tt, xx, _, _, present = aperture(geo, center, x, 64, 17)
        room = np.minimum.reduce((row, 511 - row, center - 32, len(raw) - center - 32, x - 8, 503 - x))
        keep = np.flatnonzero(present & (room > best[ids]))
        for start in range(0, len(keep), 64):
            ind = keep[start:start + 64]
            observed = raw[tt[ind, :, None], xx[ind, None, :]]
            halves = observed[..., 7:10].reshape(len(ind), 2, WIDTH, 3)
            good = (np.isfinite(observed).all(axis=(1, 2))
                    & np.any(halves != 0, axis=(2, 3)).all(axis=1)
                    & np.any(observed[..., SIDES] != 0, axis=(1, 2)))
            if good.any():
                result[ids[ind[good]]] = estimates(observed[good])
                best[ids[ind[good]]] = room[ind[good]]
    return result


def design(calls, features, arm):
    return np.column_stack((calls[:, 0], features[:, arm]))


def fit(r, project, data):
    targets, input_calls, input_features = [], [], []
    receipt = {}
    for day in DAYS[:2]:
        bank = r.engine.open_bank(data, project, day, "train")
        cal = r.engine.original(data, day, "full")
        assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
        ids, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        active = roles > 0
        calls, y = bank.calls[ids[active]], roles[active] == 2
        values = measure(r, project, data, day, calls)
        ok = np.isfinite(values).all(axis=1)
        targets.append(y[ok])
        input_calls.append(calls[ok])
        input_features.append(values[ok])
        receipt[day] = {"ship": int(y[ok].sum()), "explicit_nonship": int((~y[ok]).sum()),
                        "calibration_center_overlap": 0}
    target = np.concatenate(targets)
    calls, values = np.vstack(input_calls), np.vstack(input_features)
    models, iterations = [], {}
    for arm, name in enumerate(ARMS[1:]):
        x = design(calls, values, arm)
        scale = StandardScaler().fit(x)
        head = LogisticRegression(C=1., class_weight="balanced", max_iter=300)
        head.fit(scale.transform(x), target)
        iterations[name] = int(head.n_iter_[0])
        models.append((scale, head))
    receipt["fit_recipe"] = {"parameters_per_head": 3, "solver": "lbfgs", "iterations": iterations}
    return models, receipt


def frames(r, cfar, project, data, day, models):
    calls = r.engine.original(data, day, "full")
    observation = measure(r, project, data, day, calls)
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in DAYS[:2])
    support = np.isfinite(observation).all(axis=1)
    z = np.full_like(observation, np.nan)
    for j, (scale, head) in enumerate(models):
        z[support, j] = head.decision_function(scale.transform(design(calls[support], observation[support], j)))
    print(day, len(calls), int(support.sum()), flush=True)
    return graph, calls, z


def known_subset(r, cfar, data, late, previous):
    observations = previous(r, late)
    union = []
    groups = {}
    for day, (graph, calls, values) in late.items():
        high = calls[calls[:, 0] >= r.CUT]
        features, _ = cfar.measure(r, data, day, {"full": high})
        rows = []
        for proposal, old, (_, role, _, index) in zip(high, features["full"], graph.mark(high), strict=True):
            np.testing.assert_array_equal(proposal[1:], calls[index, 1:])
            if role in ("tp", "explicit_nonship") and np.isfinite(values[index]).all() and not np.isfinite(old).all():
                rows.append((role == "tp", calls[index, 0], *values[index]))
        groups[day] = rows
        union.extend(rows)
    for group, rows in {**groups, "combined": union}.items():
        target, *score = np.asarray(rows, dtype=float).T
        observations.setdefault("short_only", {})[group] = {
            "ship": int(target.sum()), "explicit_nonship": int((target == 0).sum()),
            "auc": {name: float(roc_auc_score(target, val)) for name, val in zip(ARMS, score, strict=True)},
        }
    assert (observations["short_only"]["combined"]["ship"],
            observations["short_only"]["combined"]["explicit_nonship"]) == (21, 15)
    return observations


def run(project, data, destination):
    spec = spec_from_file_location("_guard_iq_replay", PUBLIC / "west_rd_path_prominence/path_prominence.py")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.ARMS = replay.scene.ARMS = ARMS
    replay.HERE = HERE
    replay.fit, replay.frames = fit, frames
    previous = replay.known_at_high

    def summaries(r, late):
        from types import SimpleNamespace
        import runpy

        cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
        return known_subset(r, cfar, data, late, previous)

    replay.known_at_high = summaries
    replay.run(project, data, destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        from hashlib import sha256

        files = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_west_guard_iq_") as path:
            out = Path(path)
            run(args.project, args.data, out)
            assert all((out / name).read_bytes() == (HERE / name).read_bytes() for name in files)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {n: sha256((HERE / n).read_bytes()).hexdigest() for n in files},
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
